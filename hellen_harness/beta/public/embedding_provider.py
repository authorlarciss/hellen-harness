"""Beta re-export of embedding provider contracts (ADR-0016)."""

from __future__ import annotations

from hellen_harness.psi.contracts.alpha import DEFAULT_BATCH as DEFAULT_BATCH
from hellen_harness.psi.contracts.alpha import DEFAULT_HASH_DIMENSION as DEFAULT_HASH_DIMENSION
from hellen_harness.psi.contracts.alpha import DEFAULT_MAX_TOKENS as DEFAULT_MAX_TOKENS
from hellen_harness.psi.contracts.alpha import HASH_DIMENSION as HASH_DIMENSION
from hellen_harness.psi.contracts.alpha import HASH_MODEL_ID as HASH_MODEL_ID
from hellen_harness.psi.contracts.alpha import HASH_MODEL_KEY as HASH_MODEL_KEY
from hellen_harness.psi.contracts.alpha import HASH_PROVIDER_ID as HASH_PROVIDER_ID
from hellen_harness.psi.contracts.alpha import (
    DeterministicHashEmbeddingProvider as DeterministicHashEmbeddingProvider,
)
from hellen_harness.psi.contracts.alpha import EmbeddingBatch as EmbeddingBatch
from hellen_harness.psi.contracts.alpha import EmbeddingError as EmbeddingError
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
from hellen_harness.psi.contracts.alpha import EmbeddingResult as EmbeddingResult
from hellen_harness.psi.contracts.alpha import EmbeddingValidationError as EmbeddingValidationError
from hellen_harness.psi.contracts.alpha import HashEmbeddingProvider as HashEmbeddingProvider
from hellen_harness.psi.contracts.alpha import IEmbeddingProvider as IEmbeddingProvider
from hellen_harness.psi.contracts.alpha import get_embedding_provider as get_embedding_provider
from hellen_harness.psi.contracts.alpha import (
    resolve_embedding_provider as resolve_embedding_provider,
)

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
