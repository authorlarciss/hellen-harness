"""Embedding provider contract and deterministic hash fallback (ADR-0016).

First slice: DTOs, async provider protocol, deterministic non-semantic hash
provider for tests/fallback, and an optional in-memory registry/resolver.
No real model dependencies or HTTP adapters live here.
"""

from __future__ import annotations

import asyncio
import hashlib
import importlib
import inspect
import json
import math
import re
import socket
import threading
import urllib.error
import urllib.parse
import urllib.request
from collections.abc import Callable, Iterable, Iterator, Mapping, Sequence
from dataclasses import dataclass, field
from types import MappingProxyType
from typing import Any, Protocol, runtime_checkable

HASH_PROVIDER_ID = "hellen.hash"
HASH_MODEL_ID = "hash"
HASH_MODEL_KEY = "hellen.hash@1"
HASH_DIMENSION = 64
DEFAULT_HASH_DIMENSION = HASH_DIMENSION
DEFAULT_MAX_TOKENS = 8192
DEFAULT_BATCH = 32
DEFAULT_HTTP_TIMEOUT_S = 30.0
MAX_HTTP_RESPONSE_BYTES = 16 * 1024 * 1024
_HEADER_NAME_RE = re.compile(r"^[!#$%&'*+.^_`|~0-9A-Za-z-]+$")
_SENSITIVE_HEADER_HINTS = (
    "authorization",
    "proxy-authorization",
    "cookie",
    "token",
    "secret",
    "api-key",
    "apikey",
    "x-key",
)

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


class EmbeddingHTTPError(EmbeddingError):
    """Fail-closed HTTP embedding transport/status error."""

    code = "embedding_http_error"
    status_code: int | None = None

    def __init__(
        self,
        message: str,
        *,
        status_code: int | None = None,
        provider_id: str | None = None,
        model_key: str | None = None,
    ) -> None:
        super().__init__(message)
        self.status_code = status_code
        self.provider_id = provider_id
        self.model_key = model_key

    @property
    def status(self) -> int | None:
        return self.status_code


class EmbeddingTransportError(EmbeddingHTTPError):
    code = "embedding_transport_error"


class EmbeddingTimeoutError(EmbeddingHTTPError, TimeoutError):
    code = "embedding_timeout"


class EmbeddingResponseError(EmbeddingHTTPError):
    code = "embedding_response_error"


class EmbeddingDimensionError(EmbeddingResponseError):
    code = "embedding_dimension_mismatch"


HttpEmbeddingError = EmbeddingHTTPError
EmbeddingHttpError = EmbeddingHTTPError
HttpEmbeddingTransportError = EmbeddingTransportError
HttpEmbeddingTimeoutError = EmbeddingTimeoutError
HttpEmbeddingResponseError = EmbeddingResponseError
HttpEmbeddingDimensionError = EmbeddingDimensionError


class LocalEmbeddingError(EmbeddingError):
    """Base error for local sentence-transformers embeddings."""

    code = "local_embedding_error"


class LocalEmbeddingUnavailableError(LocalEmbeddingError, RuntimeError):
    """Optional sentence_transformers dependency/model loader unavailable."""

    code = "local_embedding_unavailable"


class LocalEmbeddingResponseError(EmbeddingResponseError):
    """Invalid local model output."""

    code = "local_embedding_response_error"


class LocalEmbeddingDimensionError(EmbeddingDimensionError):
    """Local model output dimension mismatch."""

    code = "local_embedding_dimension_mismatch"


SentenceTransformerUnavailableError = LocalEmbeddingUnavailableError
SentenceTransformerError = LocalEmbeddingError


def _validate_timeout(value: Any, *, what: str = "timeout") -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise EmbeddingValidationError(f"{what} must be a positive number")
    number = float(value)
    if not math.isfinite(number) or number <= 0:
        raise EmbeddingValidationError(f"{what} must be a positive finite number")
    return number


def _validate_headers(headers: Mapping[str, str] | None) -> Mapping[str, str]:
    if headers is None:
        return MappingProxyType({})
    if not isinstance(headers, Mapping):
        raise EmbeddingValidationError("embedding HTTP headers must be a mapping")
    cleaned: dict[str, str] = {}
    for raw_name, raw_value in headers.items():
        if not isinstance(raw_name, str) or _HEADER_NAME_RE.fullmatch(raw_name) is None:
            raise EmbeddingValidationError(f"embedding HTTP header name {raw_name!r} is invalid")
        if not isinstance(raw_value, str):
            raise EmbeddingValidationError(
                f"embedding HTTP header {raw_name!r} value must be a string"
            )
        if any(character in raw_value for character in ("\r", "\n", "\x00")):
            raise EmbeddingValidationError(
                f"embedding HTTP header {raw_name!r} contains invalid characters"
            )
        cleaned[raw_name] = raw_value
    return MappingProxyType(cleaned)


def _is_sensitive_header(name: str) -> bool:
    lowered = name.lower()
    return any(hint in lowered for hint in _SENSITIVE_HEADER_HINTS)


def _redacted_headers(
    headers: Mapping[str, str],
    *,
    secrets: Iterable[str] = (),
) -> dict[str, str]:
    secret_values = tuple(secret for secret in secrets if secret)
    result: dict[str, str] = {}
    for name, value in headers.items():
        sensitive_value = any(secret in value for secret in secret_values)
        scheme_prefix = value.lower().startswith(("bearer ", "basic "))
        if _is_sensitive_header(name) or sensitive_value or scheme_prefix:
            result[name] = "***"
        else:
            result[name] = value
    return result


def _validate_http_url(value: Any) -> str:
    if not isinstance(value, str) or not value.strip() or value != value.strip():
        raise EmbeddingValidationError("embedding URL must be a non-empty trimmed string")
    if any(character in value for character in ("\r", "\n", "\x00")):
        raise EmbeddingValidationError("embedding URL contains invalid characters")
    parts = urllib.parse.urlsplit(value)
    if parts.scheme not in {"http", "https"}:
        raise EmbeddingValidationError("embedding URL scheme must be http or https")
    if not parts.hostname:
        raise EmbeddingValidationError("embedding URL host is required")
    if parts.username is not None or parts.password is not None:
        raise EmbeddingValidationError("embedding URL must not contain credentials; use api_key")
    try:
        port = parts.port
    except ValueError as error:
        raise EmbeddingValidationError("embedding URL port is invalid") from error
    if port is not None and not (1 <= port <= 65535):
        raise EmbeddingValidationError("embedding URL port is out of range")
    return value


@dataclass(frozen=True, slots=True, repr=False)
class HttpEmbeddingConfig:
    """Configuration for OpenAI-compatible HTTP embedding endpoint."""

    url: str
    model: str
    model_key: str | None = None
    provider_id: str = "http"
    dimension: int = 64
    dtype: str = "float32"
    normalized: bool = True
    timeout: float = DEFAULT_HTTP_TIMEOUT_S
    batch: int = DEFAULT_BATCH
    api_key: str | None = None
    headers: Mapping[str, str] = field(default_factory=lambda: MappingProxyType({}))
    modality: str = "text"
    max_tokens: int = DEFAULT_MAX_TOKENS

    def __post_init__(self) -> None:
        object.__setattr__(self, "url", _validate_http_url(self.url))
        object.__setattr__(self, "model", _validate_id(self.model, what="model_id/model"))
        provider_id = _validate_id(self.provider_id, what="provider_id")
        object.__setattr__(self, "provider_id", provider_id)
        model_key = self.model_key
        if model_key is None:
            model_key = f"{provider_id}@{self.model}"
        object.__setattr__(
            self,
            "model_key",
            _validate_id(model_key, what="model_key/model"),
        )
        object.__setattr__(
            self,
            "dimension",
            _validate_positive_int(self.dimension, what="embedding dimension"),
        )
        object.__setattr__(self, "dtype", _validate_dtype(self.dtype))
        if not isinstance(self.normalized, bool):
            raise EmbeddingValidationError("embedding normalized must be a boolean")
        object.__setattr__(self, "timeout", _validate_timeout(self.timeout, what="timeout"))
        object.__setattr__(self, "batch", _validate_positive_int(self.batch, what="batch"))
        object.__setattr__(self, "modality", _validate_modality(self.modality))
        object.__setattr__(
            self,
            "max_tokens",
            _validate_positive_int(self.max_tokens, what="max_tokens"),
        )
        api_key = self.api_key
        if api_key is not None:
            if not isinstance(api_key, str) or not api_key.strip():
                raise EmbeddingValidationError("api_key must be a non-empty string or None")
            if api_key != api_key.strip() or any(
                character.isspace() or ord(character) < 32 or ord(character) == 127
                for character in api_key
            ):
                raise EmbeddingValidationError(
                    "api_key must not contain whitespace or control characters"
                )
        object.__setattr__(self, "headers", _validate_headers(self.headers))
        # Validate the derived model spec eagerly.
        _ = self.spec

    @property
    def spec(self) -> EmbeddingModelSpec:
        return EmbeddingModelSpec(
            provider_id=self.provider_id,
            model_id=self.model,
            model_key=self.model_key or f"{self.provider_id}@{self.model}",
            modality=self.modality,
            dimension=self.dimension,
            dtype=self.dtype,
            normalized=self.normalized,
            max_tokens=self.max_tokens,
            batch=self.batch,
        )

    def _secrets(self) -> tuple[str, ...]:
        secrets: list[str] = []
        if self.api_key:
            secrets.append(self.api_key)
        for name, value in self.headers.items():
            if _is_sensitive_header(name) and value:
                secrets.append(value)
                # also redact bare token after "Bearer "/scheme prefix
                if " " in value:
                    secrets.append(value.split(" ", 1)[1])
        return tuple(secret for secret in secrets if secret)

    def redacted_headers(self) -> dict[str, str]:
        headers = dict(self.headers)
        if self.api_key:
            headers = {
                key: value for key, value in headers.items() if key.lower() != "authorization"
            }
            headers["Authorization"] = "Bearer ***"
        return (
            _redacted_headers(headers)
            if not self.api_key
            else {
                key: ("***" if _is_sensitive_header(key) or key == "Authorization" else value)
                for key, value in headers.items()
            }
        )

    def to_dict(self) -> dict[str, Any]:
        return {
            "url": self.url,
            "model": self.model,
            "model_key": self.model_key,
            "provider_id": self.provider_id,
            "dimension": self.dimension,
            "dtype": self.dtype,
            "normalized": self.normalized,
            "timeout": self.timeout,
            "batch": self.batch,
            "api_key": "***" if self.api_key is not None else None,
            "headers": self.redacted_headers(),
            "modality": self.modality,
            "max_tokens": self.max_tokens,
        }

    def __repr__(self) -> str:
        return (
            "HttpEmbeddingConfig("
            f"url={self.url!r}, model={self.model!r}, model_key={self.model_key!r}, "
            f"provider_id={self.provider_id!r}, dimension={self.dimension}, "
            f"dtype={self.dtype!r}, normalized={self.normalized}, "
            f"timeout={self.timeout}, batch={self.batch}, "
            f"api_key={'***' if self.api_key is not None else None!r}, "
            f"headers={self.redacted_headers()!r}, modality={self.modality!r}, "
            f"max_tokens={self.max_tokens})"
        )

    __str__ = __repr__


EmbeddingHttpConfig = HttpEmbeddingConfig
EmbeddingHTTPConfig = HttpEmbeddingConfig
HttpEmbeddingProviderConfig = HttpEmbeddingConfig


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


class HttpEmbeddingProvider:
    """OpenAI-compatible HTTP embedding provider (stdlib urllib in thread pool)."""

    def __init__(
        self,
        config: HttpEmbeddingConfig | None = None,
        *,
        url: str | None = None,
        model: str | None = None,
        model_key: str | None = None,
        provider_id: str = "http",
        dimension: int = 64,
        dtype: str = "float32",
        normalized: bool = True,
        timeout: float = DEFAULT_HTTP_TIMEOUT_S,
        batch: int = DEFAULT_BATCH,
        api_key: str | None = None,
        headers: Mapping[str, str] | None = None,
        modality: str = "text",
        max_tokens: int = DEFAULT_MAX_TOKENS,
    ) -> None:
        if config is not None:
            overrides = (
                url is not None
                or model is not None
                or model_key is not None
                or api_key is not None
                or headers is not None
                or provider_id != "http"
                or dimension != 64
                or dtype != "float32"
                or normalized is not True
                or timeout != DEFAULT_HTTP_TIMEOUT_S
                or batch != DEFAULT_BATCH
                or modality != "text"
                or max_tokens != DEFAULT_MAX_TOKENS
            )
            if overrides:
                raise EmbeddingValidationError(
                    "pass HttpEmbeddingConfig or individual fields, not both"
                )
            selected = config
        else:
            if url is None or model is None:
                raise EmbeddingValidationError("embedding HTTP url and model are required")
            selected = HttpEmbeddingConfig(
                url=url,
                model=model,
                model_key=model_key,
                provider_id=provider_id,
                dimension=dimension,
                dtype=dtype,
                normalized=normalized,
                timeout=timeout,
                batch=batch,
                api_key=api_key,
                headers=headers if headers is not None else MappingProxyType({}),
                modality=modality,
                max_tokens=max_tokens,
            )
        self._config = selected
        self._spec = selected.spec

    @property
    def config(self) -> HttpEmbeddingConfig:
        return self._config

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
    def dimension(self) -> int:
        return self._spec.dimension

    @property
    def normalized(self) -> bool:
        return self._spec.normalized

    @property
    def url(self) -> str:
        return self._config.url

    @property
    def timeout(self) -> float:
        return self._config.timeout

    @property
    def batch(self) -> int:
        return self._config.batch

    def __repr__(self) -> str:
        return f"HttpEmbeddingProvider(config={self._config!r})"

    __str__ = __repr__

    def _secrets(self) -> tuple[str, ...]:
        return self._config._secrets()  # noqa: SLF001

    def _sanitize(self, text: str) -> str:
        sanitized = text
        for secret in self._secrets():
            if secret:
                sanitized = sanitized.replace(secret, "***")
        return sanitized

    def _request_headers(self) -> dict[str, str]:
        headers: dict[str, str] = {
            "Content-Type": "application/json",
            "Accept": "application/json",
        }
        for name, value in self._config.headers.items():
            if name.lower() == "authorization" and self._config.api_key is not None:
                continue
            headers[name] = value
        if self._config.api_key is not None:
            headers["Authorization"] = f"Bearer {self._config.api_key}"
        return headers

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
            if selected != self._spec.model_key and selected != self._spec.model_id:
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
        if not normalized_texts:
            return EmbeddingResult(
                model_key=self._spec.model_key,
                dimension=self._spec.dimension,
                vectors=(),
                provider_id=self._spec.provider_id,
                model_id=self._spec.model_id,
                modality=self._spec.modality,
                dtype=self._spec.dtype,
                normalized=self._spec.normalized,
                max_tokens=self._spec.max_tokens,
                batch=self._spec.batch,
                model_spec=self._spec,
            )
        batch_size = self._spec.batch
        chunks = [
            normalized_texts[offset : offset + batch_size]
            for offset in range(0, len(normalized_texts), batch_size)
        ]
        vectors: list[tuple[float, ...]] = []
        for chunk in chunks:
            chunk_vectors = await self._embed_chunk(chunk)
            vectors.extend(chunk_vectors)
        return EmbeddingResult(
            model_key=self._spec.model_key,
            dimension=self._spec.dimension,
            vectors=tuple(vectors),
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

    def _parse_response(self, raw_body: bytes, *, expected_count: int) -> list[tuple[float, ...]]:
        try:
            text = raw_body.decode("utf-8")
        except UnicodeDecodeError as error:
            raise EmbeddingResponseError("embedding HTTP response is not valid UTF-8") from error
        try:
            payload = json.loads(text)
        except json.JSONDecodeError as error:
            snippet = self._sanitize(text[:200])
            raise EmbeddingResponseError(
                "embedding HTTP response is not valid JSON" + (f": {snippet}" if snippet else "")
            ) from error
        if not isinstance(payload, dict):
            raise EmbeddingResponseError("embedding HTTP response must be a JSON object")
        raw_vectors: list[Any] = []
        if "data" in payload and payload["data"] is not None:
            data = payload["data"]
            if not isinstance(data, list):
                raise EmbeddingResponseError("embedding response data must be a list")
            indexed: list[tuple[int, Any]] = []
            has_index = False
            for position, item in enumerate(data):
                if not isinstance(item, dict) or "embedding" not in item:
                    raise EmbeddingResponseError(
                        f"embedding response data[{position}] must contain embedding"
                    )
                order = item.get("index", position)
                if isinstance(order, bool) or not isinstance(order, int) or order < 0:
                    raise EmbeddingResponseError(
                        f"embedding response data[{position}].index is invalid"
                    )
                if "index" in item:
                    has_index = True
                indexed.append((order, item["embedding"]))
            if has_index:
                seen = {order for order, _ in indexed}
                if len(seen) != len(indexed) or seen != set(range(len(indexed))):
                    raise EmbeddingResponseError("embedding response data indexes are invalid")
                raw_vectors = [values for _, values in sorted(indexed, key=lambda pair: pair[0])]
            else:
                raw_vectors = [values for _, values in indexed]
        elif "embeddings" in payload:
            embeddings = payload["embeddings"]
            if not isinstance(embeddings, list):
                raise EmbeddingResponseError("embedding response embeddings must be a list")
            indexed_embeddings: list[tuple[int, Any]] = []
            has_embedding_index = False
            for position, item in enumerate(embeddings):
                if isinstance(item, dict):
                    if "embedding" not in item:
                        raise EmbeddingResponseError(
                            f"embedding response embeddings[{position}] must contain embedding"
                        )
                    order = item.get("index", position)
                    if isinstance(order, bool) or not isinstance(order, int) or order < 0:
                        raise EmbeddingResponseError(
                            f"embedding response embeddings[{position}].index is invalid"
                        )
                    if "index" in item:
                        has_embedding_index = True
                    indexed_embeddings.append((order, item["embedding"]))
                else:
                    indexed_embeddings.append((position, item))
            if has_embedding_index:
                seen = {order for order, _ in indexed_embeddings}
                if len(seen) != len(indexed_embeddings) or seen != set(
                    range(len(indexed_embeddings))
                ):
                    raise EmbeddingResponseError(
                        "embedding response embeddings indexes are invalid"
                    )
                raw_vectors = [
                    values for _, values in sorted(indexed_embeddings, key=lambda pair: pair[0])
                ]
            else:
                raw_vectors = [values for _, values in indexed_embeddings]
        else:
            raise EmbeddingResponseError(
                "embedding response must contain data[].embedding or embeddings"
            )
        if len(raw_vectors) != expected_count:
            raise EmbeddingResponseError(
                "embedding response count mismatch: "
                f"expected {expected_count}, got {len(raw_vectors)}"
            )
        result: list[tuple[float, ...]] = []
        for position, raw_vector in enumerate(raw_vectors):
            if isinstance(raw_vector, (str, bytes)) or not isinstance(raw_vector, Sequence):
                raise EmbeddingResponseError(
                    f"embedding response vector {position} must be a list of numbers"
                )
            if len(raw_vector) != self._spec.dimension:
                raise EmbeddingDimensionError(
                    f"embedding dimension mismatch: expected {self._spec.dimension}, "
                    f"got {len(raw_vector)}"
                )
            vector: list[float] = []
            for index, value in enumerate(raw_vector):
                if isinstance(value, bool) or not isinstance(value, (int, float)):
                    raise EmbeddingResponseError(
                        f"embedding response vector {position}[{index}] must be a number"
                    )
                number = float(value)
                if not math.isfinite(number):
                    raise EmbeddingResponseError(
                        f"embedding response vector {position}[{index}] must be finite"
                    )
                vector.append(number)
            result.append(tuple(vector))
        return result

    def _post_sync(self, body: bytes, headers: Mapping[str, str]) -> bytes:
        request = urllib.request.Request(
            self._config.url,
            data=body,
            headers=dict(headers),
            method="POST",
        )
        try:
            with urllib.request.urlopen(  # noqa: S310 - validated http/https config URL
                request,
                timeout=self._config.timeout,
            ) as response:
                status = getattr(response, "status", None)
                if status is None:
                    status = response.getcode()
                status_code = int(status)
                raw = response.read(MAX_HTTP_RESPONSE_BYTES + 1)
                return self._validate_http_status(status_code, raw)
        except urllib.error.HTTPError as error:
            try:
                raw_error = error.read(MAX_HTTP_RESPONSE_BYTES + 1)
            except Exception:  # noqa: BLE001
                raw_error = b""
            raise EmbeddingHTTPError(
                self._http_error_message(error.code, raw_error),
                status_code=error.code,
                provider_id=self._spec.provider_id,
                model_key=self._spec.model_key,
            ) from None
        except TimeoutError as error:
            raise EmbeddingTimeoutError(
                f"embedding request timed out after {self._config.timeout:g}s"
            ) from error
        except urllib.error.URLError as error:
            reason = error.reason
            if isinstance(reason, (TimeoutError, socket.timeout)):
                raise EmbeddingTimeoutError(
                    f"embedding request timed out after {self._config.timeout:g}s"
                ) from error
            raise EmbeddingTransportError(
                f"embedding request failed: {self._sanitize(str(reason))}"
            ) from error
        except OSError as error:
            raise EmbeddingTransportError(
                f"embedding request failed: {self._sanitize(str(error))}"
            ) from error

    def _validate_http_status(self, status_code: int, raw: bytes) -> bytes:
        if status_code < 200 or status_code >= 300:
            raise EmbeddingHTTPError(
                self._http_error_message(status_code, raw),
                status_code=status_code,
                provider_id=self._spec.provider_id,
                model_key=self._spec.model_key,
            )
        if len(raw) > MAX_HTTP_RESPONSE_BYTES:
            raise EmbeddingResponseError("embedding HTTP response is too large")
        return raw

    def _http_error_message(self, status_code: int, raw: bytes) -> str:
        try:
            detail = raw[:500].decode("utf-8", "replace").strip()
        except Exception:  # noqa: BLE001
            detail = ""
        sanitized = self._sanitize(detail)
        suffix = f": {sanitized}" if sanitized else ""
        return f"embedding HTTP status {status_code}{suffix}"

    async def _embed_chunk(self, texts: Sequence[str]) -> list[tuple[float, ...]]:
        body = json.dumps(
            {"model": self._config.model, "input": list(texts)},
            ensure_ascii=False,
        ).encode("utf-8")
        headers = self._request_headers()
        try:
            raw = await asyncio.wait_for(
                asyncio.to_thread(self._post_sync, body, headers),
                timeout=self._config.timeout,
            )
        except TimeoutError as error:
            raise EmbeddingTimeoutError(
                f"embedding request timed out after {self._config.timeout:g}s"
            ) from error
        return self._parse_response(raw, expected_count=len(texts))


@dataclass(frozen=True, slots=True)
class LocalEmbeddingConfig:
    """Configuration for local sentence-transformers embedding provider."""

    model_name: str
    model_id: str | None = None
    model_key: str | None = None
    provider_id: str = "local"
    dimension: int | None = None
    normalized: bool = True
    device: str | None = "cpu"
    batch: int = DEFAULT_BATCH
    dtype: str = "float32"
    modality: str = "text"
    max_tokens: int = DEFAULT_MAX_TOKENS

    def __post_init__(self) -> None:
        object.__setattr__(
            self,
            "model_name",
            _validate_id(self.model_name, what="model_name"),
        )
        provider_id = _validate_id(self.provider_id, what="provider_id")
        object.__setattr__(self, "provider_id", provider_id)
        model_id = self.model_id if self.model_id is not None else self.model_name
        object.__setattr__(
            self,
            "model_id",
            _validate_id(model_id, what="model_id/model"),
        )
        model_key = self.model_key
        if model_key is None:
            model_key = f"{provider_id}@{model_id}"
        object.__setattr__(
            self,
            "model_key",
            _validate_id(model_key, what="model_key/model"),
        )
        if self.dimension is not None:
            object.__setattr__(
                self,
                "dimension",
                _validate_positive_int(self.dimension, what="embedding dimension"),
            )
        if not isinstance(self.normalized, bool):
            raise EmbeddingValidationError("embedding normalized must be a boolean")
        if self.device is not None:
            device = _validate_id(self.device, what="device")
            object.__setattr__(self, "device", device)
        object.__setattr__(self, "batch", _validate_positive_int(self.batch, what="batch"))
        object.__setattr__(self, "dtype", _validate_dtype(self.dtype))
        object.__setattr__(self, "modality", _validate_modality(self.modality))
        object.__setattr__(
            self,
            "max_tokens",
            _validate_positive_int(self.max_tokens, what="max_tokens"),
        )

    @property
    def spec(self) -> EmbeddingModelSpec:
        if self.dimension is None:
            raise EmbeddingValidationError(
                "dimension is required to build EmbeddingModelSpec for local provider"
            )
        return EmbeddingModelSpec(
            provider_id=self.provider_id,
            model_id=self.model_id or self.model_name,
            model_key=self.model_key or f"{self.provider_id}@{self.model_id or self.model_name}",
            modality=self.modality,
            dimension=self.dimension,
            dtype=self.dtype,
            normalized=self.normalized,
            max_tokens=self.max_tokens,
            batch=self.batch,
        )

    def to_dict(self) -> dict[str, Any]:
        return {
            "model_name": self.model_name,
            "model_id": self.model_id,
            "model_key": self.model_key,
            "provider_id": self.provider_id,
            "dimension": self.dimension,
            "normalized": self.normalized,
            "device": self.device,
            "batch": self.batch,
            "dtype": self.dtype,
            "modality": self.modality,
            "max_tokens": self.max_tokens,
        }


LocalSentenceTransformerConfig = LocalEmbeddingConfig
SentenceTransformerEmbeddingConfig = LocalEmbeddingConfig


def _default_sentence_transformer_loader(config: LocalEmbeddingConfig) -> Any:
    try:
        module = importlib.import_module("sentence_transformers")
    except ImportError as error:
        raise LocalEmbeddingUnavailableError("sentence_transformers is not installed") from error
    cls = getattr(module, "SentenceTransformer", None)
    if not callable(cls):
        raise LocalEmbeddingUnavailableError(
            "sentence_transformers.SentenceTransformer is unavailable"
        )
    kwargs: dict[str, Any] = {}
    if config.device is not None:
        kwargs["device"] = config.device
    try:
        return cls(config.model_name, **kwargs)
    except Exception as error:  # noqa: BLE001
        raise LocalEmbeddingUnavailableError(
            f"failed to load local embedding model {config.model_name!r}: "
            f"{type(error).__name__}: {error}"
        ) from error


class LocalSentenceTransformerProvider:
    """Lazy optional sentence-transformers embedding provider.

    Requires ``sentence_transformers`` only when the model is loaded; tests can
    inject ``model_loader`` without installing the dependency.
    """

    def __init__(
        self,
        config: LocalEmbeddingConfig | None = None,
        model_loader: Callable[..., Any] | None = None,
        *,
        model_name: str | None = None,
        model_id: str | None = None,
        model_key: str | None = None,
        provider_id: str = "local",
        dimension: int | None = None,
        normalized: bool = True,
        device: str | None = "cpu",
        batch: int = DEFAULT_BATCH,
        dtype: str = "float32",
        modality: str = "text",
        max_tokens: int = DEFAULT_MAX_TOKENS,
    ) -> None:
        if config is not None:
            overrides = (
                model_name is not None
                or model_id is not None
                or model_key is not None
                or provider_id != "local"
                or dimension is not None
                or normalized is not True
                or device != "cpu"
                or batch != DEFAULT_BATCH
                or dtype != "float32"
                or modality != "text"
                or max_tokens != DEFAULT_MAX_TOKENS
            )
            if overrides:
                raise EmbeddingValidationError(
                    "pass LocalEmbeddingConfig or individual fields, not both"
                )
            selected = config
        else:
            if model_name is None:
                raise EmbeddingValidationError("local embedding model_name is required")
            selected = LocalEmbeddingConfig(
                model_name=model_name,
                model_id=model_id,
                model_key=model_key,
                provider_id=provider_id,
                dimension=dimension,
                normalized=normalized,
                device=device,
                batch=batch,
                dtype=dtype,
                modality=modality,
                max_tokens=max_tokens,
            )
        self._config = selected
        self._model_loader = model_loader
        self._model: Any | None = None
        self._spec: EmbeddingModelSpec | None = (
            selected.spec if selected.dimension is not None else None
        )
        self._load_lock = threading.Lock()

    @property
    def config(self) -> LocalEmbeddingConfig:
        return self._config

    @property
    def model_spec(self) -> EmbeddingModelSpec:
        return self.spec

    @property
    def spec(self) -> EmbeddingModelSpec:
        if self._spec is not None:
            return self._spec
        # Dimension was omitted: load lazily and, if the model exposes its
        # dimension, build the spec synchronously.
        self._ensure_model_sync()
        if self._spec is None:
            raise LocalEmbeddingError(
                "local embedding dimension is unknown until first encode(); "
                "provide LocalEmbeddingConfig.dimension or model.get_sentence_embedding_dimension()"
            )
        return self._spec

    @property
    def provider_id(self) -> str:
        return self._config.provider_id

    @property
    def model_id(self) -> str | None:
        return self._config.model_id

    @property
    def model_key(self) -> str | None:
        return self._config.model_key

    @property
    def model_name(self) -> str:
        return self._config.model_name

    @property
    def dimension(self) -> int | None:
        return self._spec.dimension if self._spec is not None else self._config.dimension

    @property
    def normalized(self) -> bool:
        return self._config.normalized

    @property
    def device(self) -> str | None:
        return self._config.device

    @property
    def batch(self) -> int:
        return self._config.batch

    def __repr__(self) -> str:
        return f"LocalSentenceTransformerProvider(config={self._config!r})"

    __str__ = __repr__

    def _invoke_model_loader(self) -> Any:
        if self._model_loader is None:
            return _default_sentence_transformer_loader(self._config)
        loader = self._model_loader
        try:
            signature = inspect.signature(loader)
        except (TypeError, ValueError):
            return loader()
        parameters = signature.parameters
        kwargs: dict[str, Any] = {}
        args: list[Any] = []
        positional = [
            parameter
            for parameter in parameters.values()
            if parameter.kind
            in (inspect.Parameter.POSITIONAL_ONLY, inspect.Parameter.POSITIONAL_OR_KEYWORD)
        ]
        required_positional = [
            parameter for parameter in positional if parameter.default is inspect.Parameter.empty
        ]
        model_value = self._config.model_name
        model_kw_name: str | None = None
        if required_positional:
            first = required_positional[0]
            if first.name in {"model_name", "model", "model_id"}:
                model_kw_name = first.name
            else:
                args.append(model_value)
        if model_kw_name is None:
            for name in ("model_name", "model", "model_id"):
                if name in parameters and name not in kwargs:
                    model_kw_name = name
                    break
        if model_kw_name is not None:
            kwargs[model_kw_name] = model_value
        accepts_varargs = any(
            parameter.kind is inspect.Parameter.VAR_POSITIONAL for parameter in parameters.values()
        )
        accepts_varkw = any(
            parameter.kind is inspect.Parameter.VAR_KEYWORD for parameter in parameters.values()
        )
        if not required_positional and not positional and accepts_varargs:
            args.append(model_value)
        elif model_kw_name is None and accepts_varkw and not args:
            kwargs["model_name"] = model_value
        if "device" in parameters:
            kwargs["device"] = self._config.device
        if "batch" in parameters:
            kwargs["batch"] = self._config.batch
        if "batch_size" in parameters:
            kwargs["batch_size"] = self._config.batch
        return loader(*args, **kwargs)

    def _infer_model_dimension(self, model: Any) -> int | None:
        for name in ("get_sentence_embedding_dimension", "get_embedding_dimension"):
            getter = getattr(model, name, None)
            if not callable(getter):
                continue
            try:
                raw = getter()
            except Exception:  # noqa: BLE001
                continue
            if not isinstance(raw, bool) and isinstance(raw, int) and raw > 0:
                return raw
        for name in ("embedding_dimension", "dimension"):
            raw = getattr(model, name, None)
            if not isinstance(raw, bool) and isinstance(raw, int) and raw > 0:
                return raw
        return None

    def _set_spec_dimension(self, dimension: int) -> EmbeddingModelSpec:
        spec = EmbeddingModelSpec(
            provider_id=self._config.provider_id,
            model_id=self._config.model_id or self._config.model_name,
            model_key=self._config.model_key
            or f"{self._config.provider_id}@{self._config.model_id or self._config.model_name}",
            modality=self._config.modality,
            dimension=dimension,
            dtype=self._config.dtype,
            normalized=self._config.normalized,
            max_tokens=self._config.max_tokens,
            batch=self._config.batch,
        )
        self._spec = spec
        return spec

    def _ensure_model_sync(self) -> Any:
        if self._model is not None:
            return self._model
        with self._load_lock:
            if self._model is not None:
                return self._model
            try:
                model = self._invoke_model_loader()
            except LocalEmbeddingUnavailableError:
                raise
            except Exception as error:  # noqa: BLE001
                raise LocalEmbeddingUnavailableError(
                    f"failed to load local embedding model {self._config.model_name!r}: "
                    f"{type(error).__name__}: {error}"
                ) from error
            if model is None:
                raise LocalEmbeddingUnavailableError(
                    f"local embedding model loader returned None for {self._config.model_name!r}"
                )
            self._model = model
            if self._spec is None:
                inferred = self._infer_model_dimension(model)
                if inferred is not None:
                    self._set_spec_dimension(inferred)
            return model

    def _require_spec(self) -> EmbeddingModelSpec:
        if self._spec is not None:
            return self._spec
        inferred = self._infer_model_dimension(self._model)
        if inferred is not None:
            return self._set_spec_dimension(inferred)
        raise LocalEmbeddingError(
            "local embedding dimension could not be determined; "
            "configure LocalEmbeddingConfig.dimension explicitly"
        )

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
            if request.modality is not None and request.modality != self._config.modality:
                raise EmbeddingModelMismatchError(
                    f"modality mismatch: provider supports {self._config.modality!r}, "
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
            allowed_keys = {
                key
                for key in (
                    self._config.model_key,
                    self._config.model_id,
                    self._config.model_name,
                )
                if key is not None
            }
            if selected not in allowed_keys:
                raise EmbeddingModelMismatchError(
                    f"model mismatch: provider {self._config.model_key!r} cannot serve {selected!r}"
                )
        return normalized_texts, selected

    @staticmethod
    def _coerce_vectors(raw: Any) -> list[Any]:
        if hasattr(raw, "tolist") and callable(raw.tolist):
            raw = raw.tolist()
        if isinstance(raw, (str, bytes, bytearray)) or not isinstance(raw, Sequence):
            try:
                raw = list(raw)
            except TypeError as error:
                raise LocalEmbeddingResponseError(
                    "local embedding model output must be a sequence of vectors"
                ) from error
        values = list(raw)
        if values and all(
            not isinstance(item, (str, bytes, bytearray))
            and isinstance(item, (int, float))
            and not isinstance(item, bool)
            for item in values
        ):
            return [values]
        return values

    def _validate_vectors(
        self,
        raw_vectors: list[Any],
        *,
        expected_count: int,
    ) -> tuple[tuple[float, ...], ...]:
        if len(raw_vectors) != expected_count:
            raise LocalEmbeddingResponseError(
                f"local embedding output count mismatch: expected {expected_count}, "
                f"got {len(raw_vectors)}"
            )
        configured_dimension = (
            self._spec.dimension if self._spec is not None else self._config.dimension
        )
        vectors: list[tuple[float, ...]] = []
        detected_dimension: int | None = configured_dimension
        for position, raw_vector in enumerate(raw_vectors):
            if hasattr(raw_vector, "tolist") and callable(raw_vector.tolist):
                raw_vector = raw_vector.tolist()
            if isinstance(raw_vector, (str, bytes, bytearray)) or not isinstance(
                raw_vector, Sequence
            ):
                raise LocalEmbeddingResponseError(
                    f"local embedding vector {position} must be a sequence of numbers"
                )
            if detected_dimension is None:
                detected_dimension = len(raw_vector)
                if detected_dimension < 1:
                    raise LocalEmbeddingDimensionError(
                        "local embedding vectors must have at least one dimension"
                    )
            if len(raw_vector) != detected_dimension:
                raise LocalEmbeddingDimensionError(
                    f"local embedding dimension mismatch: expected {detected_dimension}, "
                    f"got {len(raw_vector)}"
                )
            vector: list[float] = []
            for index, value in enumerate(raw_vector):
                if isinstance(value, bool) or not isinstance(value, (int, float)):
                    raise LocalEmbeddingResponseError(
                        f"local embedding vector {position}[{index}] must be a number"
                    )
                number = float(value)
                if not math.isfinite(number):
                    raise LocalEmbeddingResponseError(
                        f"local embedding vector {position}[{index}] must be finite"
                    )
                vector.append(number)
            vectors.append(tuple(vector))
        if detected_dimension is None:
            raise LocalEmbeddingError("local embedding dimension is unknown for empty output")
        if self._spec is None:
            self._set_spec_dimension(detected_dimension)
        elif self._spec.dimension != detected_dimension:
            raise LocalEmbeddingDimensionError(
                f"local embedding dimension mismatch: expected {self._spec.dimension}, "
                f"got {detected_dimension}"
            )
        return tuple(vectors)

    def _encode_sync(self, texts: Sequence[str]) -> tuple[tuple[float, ...], ...]:
        model = self._ensure_model_sync()
        encode = getattr(model, "encode", None)
        if not callable(encode):
            raise LocalEmbeddingError("local embedding model has no encode() method")
        kwargs: dict[str, Any] = {
            "normalize_embeddings": self._config.normalized,
        }
        try:
            signature = inspect.signature(encode)
        except (TypeError, ValueError):
            signature = None
        if signature is not None:
            parameters = signature.parameters
            if "batch_size" in parameters or any(
                parameter.kind is inspect.Parameter.VAR_KEYWORD for parameter in parameters.values()
            ):
                kwargs["batch_size"] = self._config.batch
        try:
            raw = encode(list(texts), **kwargs)
        except Exception as error:  # noqa: BLE001
            raise LocalEmbeddingResponseError(
                f"local embedding encode failed: {type(error).__name__}: {error}"
            ) from error
        raw_vectors = self._coerce_vectors(raw)
        return self._validate_vectors(raw_vectors, expected_count=len(texts))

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
        if not normalized_texts:
            if self._spec is None:
                await asyncio.to_thread(self._ensure_model_sync)
            spec = self._require_spec()
            return EmbeddingResult(
                model_key=spec.model_key,
                dimension=spec.dimension,
                vectors=(),
                provider_id=spec.provider_id,
                model_id=spec.model_id,
                modality=spec.modality,
                dtype=spec.dtype,
                normalized=spec.normalized,
                max_tokens=spec.max_tokens,
                batch=spec.batch,
                model_spec=spec,
            )
        vectors = await asyncio.to_thread(self._encode_sync, normalized_texts)
        spec = self._require_spec()
        return EmbeddingResult(
            model_key=spec.model_key,
            dimension=spec.dimension,
            vectors=vectors,
            provider_id=spec.provider_id,
            model_id=spec.model_id,
            modality=spec.modality,
            dtype=spec.dtype,
            normalized=spec.normalized,
            max_tokens=spec.max_tokens,
            batch=spec.batch,
            model_spec=spec,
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


LocalEmbeddingProvider = LocalSentenceTransformerProvider
SentenceTransformerEmbeddingProvider = LocalSentenceTransformerProvider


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
    "SentenceTransformerError",
    "SentenceTransformerUnavailableError",
    "LocalEmbeddingDimensionError",
    "LocalEmbeddingResponseError",
    "LocalEmbeddingUnavailableError",
    "LocalEmbeddingError",
    "SentenceTransformerEmbeddingProvider",
    "LocalEmbeddingProvider",
    "LocalSentenceTransformerProvider",
    "SentenceTransformerEmbeddingConfig",
    "LocalSentenceTransformerConfig",
    "LocalEmbeddingConfig",
    "HttpEmbeddingDimensionError",
    "EmbeddingHTTPConfig",
    "EmbeddingHttpError",
    "HttpEmbeddingProvider",
    "HttpEmbeddingProviderConfig",
    "EmbeddingHttpConfig",
    "HttpEmbeddingConfig",
    "HttpEmbeddingResponseError",
    "HttpEmbeddingTimeoutError",
    "HttpEmbeddingTransportError",
    "HttpEmbeddingError",
    "EmbeddingDimensionError",
    "EmbeddingResponseError",
    "EmbeddingTimeoutError",
    "EmbeddingTransportError",
    "EmbeddingHTTPError",
    "MAX_HTTP_RESPONSE_BYTES",
    "DEFAULT_HTTP_TIMEOUT_S",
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
