"""Beta re-export of embedding provider contracts (ADR-0016)."""

from __future__ import annotations

from hellen_harness.psi.contracts.alpha import DEFAULT_BATCH as DEFAULT_BATCH
from hellen_harness.psi.contracts.alpha import DEFAULT_HASH_DIMENSION as DEFAULT_HASH_DIMENSION
from hellen_harness.psi.contracts.alpha import DEFAULT_HTTP_TIMEOUT_S as DEFAULT_HTTP_TIMEOUT_S
from hellen_harness.psi.contracts.alpha import DEFAULT_MAX_TOKENS as DEFAULT_MAX_TOKENS
from hellen_harness.psi.contracts.alpha import HASH_DIMENSION as HASH_DIMENSION
from hellen_harness.psi.contracts.alpha import HASH_MODEL_ID as HASH_MODEL_ID
from hellen_harness.psi.contracts.alpha import HASH_MODEL_KEY as HASH_MODEL_KEY
from hellen_harness.psi.contracts.alpha import HASH_PROVIDER_ID as HASH_PROVIDER_ID
from hellen_harness.psi.contracts.alpha import MAX_HTTP_RESPONSE_BYTES as MAX_HTTP_RESPONSE_BYTES
from hellen_harness.psi.contracts.alpha import (
    DeterministicHashEmbeddingProvider as DeterministicHashEmbeddingProvider,
)
from hellen_harness.psi.contracts.alpha import EmbeddingBatch as EmbeddingBatch
from hellen_harness.psi.contracts.alpha import EmbeddingDimensionError as EmbeddingDimensionError
from hellen_harness.psi.contracts.alpha import EmbeddingError as EmbeddingError
from hellen_harness.psi.contracts.alpha import EmbeddingHTTPConfig as EmbeddingHTTPConfig
from hellen_harness.psi.contracts.alpha import EmbeddingHttpConfig as EmbeddingHttpConfig
from hellen_harness.psi.contracts.alpha import EmbeddingHTTPError as EmbeddingHTTPError
from hellen_harness.psi.contracts.alpha import EmbeddingHttpError as EmbeddingHttpError
from hellen_harness.psi.contracts.alpha import (
    EmbeddingModelMismatchError as EmbeddingModelMismatchError,
)
from hellen_harness.psi.contracts.alpha import EmbeddingModelSpec as EmbeddingModelSpec
from hellen_harness.psi.contracts.alpha import EmbeddingProvider as EmbeddingProvider
from hellen_harness.psi.contracts.alpha import (
    EmbeddingProviderNotFoundError as EmbeddingProviderNotFoundError,
)
from hellen_harness.psi.contracts.alpha import (
    EmbeddingProviderRegistry as EmbeddingProviderRegistry,
)
from hellen_harness.psi.contracts.alpha import (
    EmbeddingProviderResolver as EmbeddingProviderResolver,
)
from hellen_harness.psi.contracts.alpha import EmbeddingRegistry as EmbeddingRegistry
from hellen_harness.psi.contracts.alpha import EmbeddingRequest as EmbeddingRequest
from hellen_harness.psi.contracts.alpha import EmbeddingResolver as EmbeddingResolver
from hellen_harness.psi.contracts.alpha import EmbeddingResponseError as EmbeddingResponseError
from hellen_harness.psi.contracts.alpha import EmbeddingResult as EmbeddingResult
from hellen_harness.psi.contracts.alpha import EmbeddingTimeoutError as EmbeddingTimeoutError
from hellen_harness.psi.contracts.alpha import EmbeddingTransportError as EmbeddingTransportError
from hellen_harness.psi.contracts.alpha import EmbeddingValidationError as EmbeddingValidationError
from hellen_harness.psi.contracts.alpha import HashEmbeddingProvider as HashEmbeddingProvider
from hellen_harness.psi.contracts.alpha import HttpEmbeddingConfig as HttpEmbeddingConfig
from hellen_harness.psi.contracts.alpha import (
    HttpEmbeddingDimensionError as HttpEmbeddingDimensionError,
)
from hellen_harness.psi.contracts.alpha import HttpEmbeddingError as HttpEmbeddingError
from hellen_harness.psi.contracts.alpha import HttpEmbeddingProvider as HttpEmbeddingProvider
from hellen_harness.psi.contracts.alpha import (
    HttpEmbeddingProviderConfig as HttpEmbeddingProviderConfig,
)
from hellen_harness.psi.contracts.alpha import (
    HttpEmbeddingResponseError as HttpEmbeddingResponseError,
)
from hellen_harness.psi.contracts.alpha import (
    HttpEmbeddingTimeoutError as HttpEmbeddingTimeoutError,
)
from hellen_harness.psi.contracts.alpha import (
    HttpEmbeddingTransportError as HttpEmbeddingTransportError,
)
from hellen_harness.psi.contracts.alpha import IEmbeddingProvider as IEmbeddingProvider
from hellen_harness.psi.contracts.alpha import LocalEmbeddingConfig as LocalEmbeddingConfig
from hellen_harness.psi.contracts.alpha import (
    LocalEmbeddingDimensionError as LocalEmbeddingDimensionError,
)
from hellen_harness.psi.contracts.alpha import LocalEmbeddingError as LocalEmbeddingError
from hellen_harness.psi.contracts.alpha import LocalEmbeddingProvider as LocalEmbeddingProvider
from hellen_harness.psi.contracts.alpha import (
    LocalEmbeddingResponseError as LocalEmbeddingResponseError,
)
from hellen_harness.psi.contracts.alpha import (
    LocalEmbeddingUnavailableError as LocalEmbeddingUnavailableError,
)
from hellen_harness.psi.contracts.alpha import (
    LocalSentenceTransformerConfig as LocalSentenceTransformerConfig,
)
from hellen_harness.psi.contracts.alpha import (
    LocalSentenceTransformerProvider as LocalSentenceTransformerProvider,
)
from hellen_harness.psi.contracts.alpha import OnnxEmbeddingConfig as OnnxEmbeddingConfig
from hellen_harness.psi.contracts.alpha import (
    OnnxEmbeddingDimensionError as OnnxEmbeddingDimensionError,
)
from hellen_harness.psi.contracts.alpha import OnnxEmbeddingError as OnnxEmbeddingError
from hellen_harness.psi.contracts.alpha import OnnxEmbeddingProvider as OnnxEmbeddingProvider
from hellen_harness.psi.contracts.alpha import (
    OnnxEmbeddingResponseError as OnnxEmbeddingResponseError,
)
from hellen_harness.psi.contracts.alpha import (
    OnnxEmbeddingUnavailableError as OnnxEmbeddingUnavailableError,
)
from hellen_harness.psi.contracts.alpha import (
    SentenceTransformerEmbeddingConfig as SentenceTransformerEmbeddingConfig,
)
from hellen_harness.psi.contracts.alpha import (
    SentenceTransformerEmbeddingProvider as SentenceTransformerEmbeddingProvider,
)
from hellen_harness.psi.contracts.alpha import SentenceTransformerError as SentenceTransformerError
from hellen_harness.psi.contracts.alpha import (
    SentenceTransformerUnavailableError as SentenceTransformerUnavailableError,
)
from hellen_harness.psi.contracts.alpha import get_embedding_provider as get_embedding_provider
from hellen_harness.psi.contracts.alpha import (
    resolve_embedding_provider as resolve_embedding_provider,
)

__all__ = [
    "OnnxEmbeddingConfig",
    "OnnxEmbeddingProvider",
    "OnnxEmbeddingError",
    "OnnxEmbeddingUnavailableError",
    "OnnxEmbeddingResponseError",
    "OnnxEmbeddingDimensionError",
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
    "DEFAULT_HTTP_TIMEOUT_S",
    "MAX_HTTP_RESPONSE_BYTES",
    "EmbeddingHTTPError",
    "EmbeddingTransportError",
    "EmbeddingTimeoutError",
    "EmbeddingResponseError",
    "EmbeddingDimensionError",
    "HttpEmbeddingError",
    "HttpEmbeddingTransportError",
    "HttpEmbeddingTimeoutError",
    "HttpEmbeddingResponseError",
    "HttpEmbeddingConfig",
    "EmbeddingHttpConfig",
    "HttpEmbeddingProviderConfig",
    "HttpEmbeddingProvider",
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
