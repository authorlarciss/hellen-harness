"""tau/beta: ADR-0016 embedding provider contract first slice."""

from __future__ import annotations

import math
from dataclasses import replace
from typing import Any

import pytest

from hellen_harness.alpha.public import embedding_provider as alpha_module
from hellen_harness.beta.public import embedding_provider as beta_module
from hellen_harness.beta.public.embedding_provider import (
    DEFAULT_BATCH,
    DEFAULT_MAX_TOKENS,
    HASH_DIMENSION,
    HASH_MODEL_ID,
    HASH_MODEL_KEY,
    HASH_PROVIDER_ID,
    EmbeddingBatch,
    EmbeddingModelMismatchError,
    EmbeddingModelSpec,
    EmbeddingProviderNotFoundError,
    EmbeddingProviderRegistry,
    EmbeddingProviderResolver,
    EmbeddingRequest,
    EmbeddingResult,
    HashEmbeddingProvider,
    IEmbeddingProvider,
    resolve_embedding_provider,
)


def _spec(**overrides: Any) -> EmbeddingModelSpec:
    values: dict[str, Any] = {
        "provider_id": "acme.embed",
        "model_id": "embed-1",
        "model_key": "acme.embed@1",
        "modality": "text",
        "dimension": 8,
        "dtype": "float32",
        "normalized": True,
        "max_tokens": 512,
        "batch": 4,
    }
    values.update(overrides)
    return EmbeddingModelSpec(**values)


def _norm(vector: tuple[float, ...]) -> float:
    return math.sqrt(sum(value * value for value in vector))


class CustomProvider:
    def __init__(self, spec: EmbeddingModelSpec | None = None) -> None:
        self._spec = spec or _spec()

    @property
    def spec(self) -> EmbeddingModelSpec:
        return self._spec

    async def embed(
        self,
        texts: Any,
        *,
        model_key: str | None = None,
    ) -> EmbeddingResult:
        if model_key is not None and model_key != self._spec.model_key:
            raise EmbeddingModelMismatchError("model mismatch")
        values = tuple(texts)
        vectors = tuple(
            tuple(1.0 if index == position else 0.0 for index in range(self._spec.dimension))
            for position, _text in enumerate(values)
        )
        return EmbeddingResult(
            model_key=self._spec.model_key,
            dimension=self._spec.dimension,
            vectors=vectors,
            provider_id=self._spec.provider_id,
            model_id=self._spec.model_id,
            normalized=self._spec.normalized,
            model_spec=self._spec,
        )


def test_embedding_model_spec_defaults_and_validation() -> None:
    spec = EmbeddingModelSpec(
        provider_id="acme.embed",
        model_id="embed-1",
        model_key="acme.embed@1",
    )
    assert spec.provider_id == "acme.embed"
    assert spec.model_id == "embed-1"
    assert spec.model_key == "acme.embed@1"
    assert spec.modality == "text"
    assert spec.dimension == HASH_DIMENSION
    assert spec.dtype == "float32"
    assert spec.normalized is True
    assert spec.max_tokens == DEFAULT_MAX_TOKENS
    assert spec.batch == DEFAULT_BATCH
    assert spec.key == spec.model_key
    assert spec.model == spec.model_id
    assert spec.provider == spec.provider_id
    assert spec.to_dict()["model_key"] == "acme.embed@1"

    hash_spec = HashEmbeddingProvider().spec
    assert hash_spec.provider_id == HASH_PROVIDER_ID == "hellen.hash"
    assert hash_spec.model_id == HASH_MODEL_ID
    assert hash_spec.model_key == HASH_MODEL_KEY == "hellen.hash@1"
    assert hash_spec.dimension == HASH_DIMENSION == 64
    assert hash_spec.normalized is True
    assert hash_spec.dtype == "float32"
    assert hash_spec.modality == "text"
    assert hash_spec.max_tokens > 0
    assert hash_spec.batch > 0

    for overrides in (
        {"provider_id": ""},
        {"provider_id": " bad"},
        {"provider_id": "bad id"},
        {"model_id": ""},
        {"model_id": "bad id"},
        {"model_key": ""},
        {"model_key": "bad key"},
        {"modality": "bogus"},
        {"modality": ""},
        {"dimension": 0},
        {"dimension": -1},
        {"dimension": True},
        {"dimension": 1.5},
        {"dtype": "bogus"},
        {"normalized": "yes"},
        {"normalized": 1},
        {"max_tokens": 0},
        {"max_tokens": True},
        {"batch": 0},
        {"batch": False},
    ):
        with pytest.raises(ValueError):
            _spec(**overrides)

    with pytest.raises(ValueError):
        replace(spec, dimension=0)
    with pytest.raises(ValueError):
        replace(spec, normalized=None)  # type: ignore[arg-type]


def test_provider_protocol_contract_runtime_checkable() -> None:
    provider = HashEmbeddingProvider()
    assert isinstance(provider, IEmbeddingProvider)
    assert provider.provider_id == "hellen.hash"
    assert provider.model_key == "hellen.hash@1"
    assert provider.model_spec is provider.spec
    assert provider.dimension == 64
    assert provider.normalized is True
    assert provider.modality == "text"
    assert provider.dtype == "float32"
    assert provider.max_tokens > 0
    assert provider.batch > 0

    custom = CustomProvider()
    assert isinstance(custom, IEmbeddingProvider)

    class MissingSpec:
        async def embed(self, texts: Any, *, model_key: str | None = None) -> Any:
            del texts, model_key
            return None

    assert not isinstance(MissingSpec(), IEmbeddingProvider)


async def test_hash_provider_deterministic_vectors_and_result_metadata() -> None:
    provider = HashEmbeddingProvider()
    first = await provider.embed(["hello"])
    again = await provider.embed(["hello"])
    fresh = await HashEmbeddingProvider().embed(["hello"])
    other = await provider.embed(["world"])
    unicode_one = await provider.embed(["привет"])
    unicode_two = await HashEmbeddingProvider().embed(["привет"])

    assert isinstance(first, EmbeddingResult)
    assert first.model_key == "hellen.hash@1"
    assert first.provider_id == "hellen.hash"
    assert first.model_id == "hash"
    assert first.dimension == 64
    assert first.dtype == "float32"
    assert first.normalized is True
    assert first.modality == "text"
    assert first.count == 1
    assert len(first) == 1
    assert first.vector == first.vectors[0]
    assert first.embeddings == first.vectors
    assert first[0] == first.vectors[0]
    assert list(first) == [first.vectors[0]]

    assert first.vectors == again.vectors == fresh.vectors
    assert first.vectors != other.vectors
    assert unicode_one.vectors == unicode_two.vectors
    vector = first.vectors[0]
    assert len(vector) == 64
    assert all(isinstance(value, float) and math.isfinite(value) for value in vector)
    assert all(-1.0 <= value <= 1.0 for value in vector)
    assert math.isclose(_norm(vector), 1.0, rel_tol=1e-9, abs_tol=1e-9)
    assert first.model_spec is provider.spec
    assert first.to_dict()["vectors"] == [list(vector)]


async def test_hash_provider_multiple_texts_empty_and_empty_string() -> None:
    provider = HashEmbeddingProvider()
    texts = ["one", "two", "three"]
    single = [await provider.embed([text]) for text in texts]
    result = await provider.embed(texts)
    assert result.count == 3
    assert len(result.vectors) == 3
    assert result.vectors == tuple(item.vectors[0] for item in single)
    assert len(set(result.vectors)) == 3
    assert all(math.isclose(_norm(vector), 1.0, abs_tol=1e-9) for vector in result.vectors)

    empty = await provider.embed([])
    assert isinstance(empty, EmbeddingResult)
    assert empty.vectors == ()
    assert empty.embeddings == ()
    assert empty.count == 0
    assert empty.empty is True
    assert empty.vector is None
    assert empty.dimension == 64
    assert empty.model_key == "hellen.hash@1"

    empty_request = await provider.embed(EmbeddingRequest())
    assert empty_request.vectors == ()
    assert empty_request.count == 0

    empty_text = await provider.embed([""])
    assert empty_text.count == 1
    assert empty_text.vectors[0]
    assert math.isclose(_norm(empty_text.vectors[0]), 1.0, abs_tol=1e-9)

    single_string = await provider.embed("hello")
    assert single_string.vectors == (await provider.embed(["hello"])).vectors


async def test_hash_provider_unnormalized_and_custom_dimension() -> None:
    unnormalized = HashEmbeddingProvider(dimension=16, normalized=False)
    assert unnormalized.spec.dimension == 16
    assert unnormalized.spec.normalized is False
    result = await unnormalized.embed(["abc"])
    assert result.dimension == 16
    assert result.normalized is False
    vector = result.vectors[0]
    assert len(vector) == 16
    assert all(math.isfinite(value) for value in vector)
    assert await unnormalized.embed(["abc"]) == result
    assert await unnormalized.embed(["abc", "def"]) != result

    normalized_small = HashEmbeddingProvider(dimension=8)
    small = await normalized_small.embed(["abc"])
    assert small.dimension == 8
    assert math.isclose(_norm(small.vectors[0]), 1.0, abs_tol=1e-9)

    with pytest.raises(ValueError):
        HashEmbeddingProvider(dimension=0)
    with pytest.raises(ValueError):
        HashEmbeddingProvider(normalized="yes")  # type: ignore[arg-type]


async def test_hash_provider_model_mismatch_requests_and_batches() -> None:
    provider = HashEmbeddingProvider()
    matching = await provider.embed(["x"], model_key=HASH_MODEL_KEY)
    assert matching.model_key == HASH_MODEL_KEY
    alias = await provider.embed(["x"], model=HASH_MODEL_KEY)
    assert alias.vectors == matching.vectors

    with pytest.raises(EmbeddingModelMismatchError):
        await provider.embed(["x"], model_key="other.model@1")
    with pytest.raises(EmbeddingModelMismatchError):
        await provider.embed(["x"], model="other.model@1")
    with pytest.raises(EmbeddingModelMismatchError):
        await provider.embed(EmbeddingRequest(texts=("x",), model_key="other.model@1"))
    with pytest.raises(EmbeddingModelMismatchError):
        await provider.embed(request=EmbeddingRequest(texts=("x",), model_key="other.model@1"))
    with pytest.raises(EmbeddingModelMismatchError):
        await provider.embed(["x"], model=HASH_MODEL_KEY, model_key="other@1")

    request = EmbeddingRequest(
        texts=("a", "b", "c"),
        model_key=HASH_MODEL_KEY,
    )
    from_request = await provider.embed(request)
    direct = await provider.embed(["a", "b", "c"], model_key=HASH_MODEL_KEY)
    assert from_request.vectors == direct.vectors

    request_alias = EmbeddingRequest(
        texts=("a",),
        model_key=HASH_MODEL_KEY,
        modality="text",
    )
    assert (await provider.embed(request_alias)).count == 1
    with pytest.raises(EmbeddingModelMismatchError):
        await provider.embed(EmbeddingRequest(texts=("a",), modality="image"))

    batches = request.batches(2)
    assert [batch.texts for batch in batches] == [("a", "b"), ("c",)]
    assert [batch.start for batch in batches] == [0, 2]
    assert batches[0].end == 2
    assert len(batches[1]) == 1
    assert batches[0].to_request() == EmbeddingRequest(
        texts=("a", "b"),
        model_key=HASH_MODEL_KEY,
    )
    assert (await provider.embed_batch(batches[0])).count == 2
    assert (await provider.embed_many(batches[1])).count == 1
    assert (await provider.embed_request(request)).count == 3

    for bad in (
        [b"bytes"],
        [123],
        ["bad\ud800"],
    ):
        with pytest.raises(ValueError):
            await provider.embed(bad)  # type: ignore[arg-type]


async def test_embedding_request_batch_and_result_validation() -> None:
    with pytest.raises(ValueError):
        EmbeddingRequest(texts=["ok", 123])  # type: ignore[arg-type]
    with pytest.raises(ValueError):
        EmbeddingRequest(texts=["bad\ud800"])  # type: ignore[arg-type]
    with pytest.raises(ValueError):
        EmbeddingRequest(texts=["a"], model_key="bad key")  # type: ignore[arg-type]
    with pytest.raises(ValueError):
        EmbeddingRequest(texts=["a"], modality="bogus")  # type: ignore[arg-type]
    with pytest.raises(ValueError):
        EmbeddingRequest(text="a", texts=("b",))
    assert EmbeddingRequest(text="a").texts == ("a",)
    assert EmbeddingRequest(texts="a").texts == ("a",)  # type: ignore[arg-type]

    with pytest.raises(ValueError):
        EmbeddingBatch(texts=["a"], start=-1)  # type: ignore[arg-type]
    with pytest.raises(ValueError):
        EmbeddingBatch(texts=["a"], model_key="bad key")  # type: ignore[arg-type]
    with pytest.raises(ValueError):
        EmbeddingBatch(text="a", texts=("b",))
    assert EmbeddingBatch(text="a").texts == ("a",)
    assert EmbeddingBatch(texts=["a", "b"], start=1).end == 3  # type: ignore[arg-type]

    valid = EmbeddingResult(
        model_key=HASH_MODEL_KEY,
        dimension=2,
        vectors=((1.0, 0.0), (0.0, -1.0)),
        normalized=True,
    )
    assert valid.count == 2
    assert valid.embeddings == valid.vectors
    unnormalized_result = EmbeddingResult(
        model_key=HASH_MODEL_KEY,
        dimension=2,
        vectors=((3.0, 4.0),),
        normalized=False,
    )
    assert unnormalized_result.vectors == ((3.0, 4.0),)

    for overrides in (
        {"model_key": ""},
        {"dimension": 0},
        {"dimension": True},
        {"vectors": ((1.0, 0.0),), "dimension": 3},
        {"vectors": ((math.nan, 0.0),), "dimension": 2, "normalized": False},
        {"vectors": ((True, 0.0),), "dimension": 2, "normalized": False},
        {"vectors": ((3.0, 4.0),), "dimension": 2, "normalized": True},
        {"vectors": ((0.0, 0.0),), "dimension": 2, "normalized": True},
        {"normalized": "yes"},
        {"provider_id": "bad id"},
    ):
        values: dict[str, Any] = {
            "model_key": HASH_MODEL_KEY,
            "dimension": 2,
            "vectors": ((1.0, 0.0),),
            "normalized": True,
        }
        values.update(overrides)
        with pytest.raises(ValueError):
            EmbeddingResult(**values)

    mismatched_spec = HashEmbeddingProvider().spec
    with pytest.raises(ValueError):
        EmbeddingResult(
            model_key="other@1",
            dimension=2,
            vectors=((1.0, 0.0),),
            model_spec=mismatched_spec,
        )


def test_embedding_provider_registry_and_resolver() -> None:
    registry = EmbeddingProviderRegistry()
    assert "hellen.hash@1" in registry
    assert len(registry) >= 1
    assert HASH_MODEL_KEY in registry.model_keys
    assert isinstance(registry.resolve(), HashEmbeddingProvider)
    assert isinstance(registry.resolve(HASH_MODEL_KEY), HashEmbeddingProvider)
    assert isinstance(registry.get(HASH_MODEL_KEY), HashEmbeddingProvider)
    assert registry[HASH_MODEL_KEY].spec.model_key == HASH_MODEL_KEY

    custom_provider = CustomProvider()
    registry.register(custom_provider)
    assert registry.resolve("acme.embed@1") is custom_provider
    assert custom_provider in list(registry)
    assert custom_provider in registry.providers
    # Re-registering identical spec replaces/idempotently succeeds.
    replacement = CustomProvider(custom_provider.spec)
    registry.register(replacement)
    assert registry.resolve("acme.embed@1") is replacement
    with pytest.raises(ValueError):
        registry.register(CustomProvider(_spec(model_key="acme.embed@1", dimension=16)))
    with pytest.raises(EmbeddingProviderNotFoundError):
        registry.resolve("missing@1")
    with pytest.raises(LookupError):
        registry.get("missing@1")
    with pytest.raises(ValueError):
        registry.register(object())  # type: ignore[arg-type]

    empty_registry = EmbeddingProviderRegistry(include_hash=False)
    assert len(empty_registry) == 0
    assert empty_registry.model_keys == ()
    with pytest.raises(EmbeddingProviderNotFoundError):
        empty_registry.resolve(HASH_MODEL_KEY)

    assert isinstance(resolve_embedding_provider(), HashEmbeddingProvider)
    assert isinstance(resolve_embedding_provider(HASH_MODEL_KEY), HashEmbeddingProvider)
    resolved = resolve_embedding_provider("acme.embed@1", registry=registry)
    assert resolved is replacement
    resolved_from_providers = resolve_embedding_provider(
        "acme.embed@1",
        providers=[custom_provider],
    )
    assert isinstance(resolved_from_providers, CustomProvider)
    with pytest.raises(EmbeddingProviderNotFoundError):
        resolve_embedding_provider("missing@1")

    resolver = EmbeddingProviderResolver(providers=[custom_provider])
    assert resolver.registry.resolve(HASH_MODEL_KEY).spec.model_key == HASH_MODEL_KEY
    assert resolver.resolve("acme.embed@1") is custom_provider
    assert resolver.get("acme.embed@1") is custom_provider


def test_embedding_provider_contracts_exports() -> None:
    from hellen_harness.alpha.public import EmbeddingModelSpec as AlphaSpec
    from hellen_harness.alpha.public import HashEmbeddingProvider as AlphaHash
    from hellen_harness.beta.public import EmbeddingModelSpec as PublicSpec
    from hellen_harness.beta.public import HashEmbeddingProvider as PublicHash
    from hellen_harness.beta.public import IEmbeddingProvider as PublicProtocol
    from hellen_harness.psi.contracts.alpha import (
        EmbeddingModelSpec as AlphaContractSpec,
    )
    from hellen_harness.psi.contracts.beta import (
        EmbeddingModelSpec as BetaContractSpec,
    )
    from hellen_harness.psi.contracts.beta import (
        HashEmbeddingProvider as BetaContractHash,
    )
    from hellen_harness.psi.contracts.beta import (
        IEmbeddingProvider as BetaContractProtocol,
    )

    assert AlphaSpec is EmbeddingModelSpec is PublicSpec is AlphaContractSpec is BetaContractSpec
    assert AlphaHash is HashEmbeddingProvider is PublicHash is BetaContractHash
    assert PublicProtocol is BetaContractProtocol is IEmbeddingProvider
    assert alpha_module.HashEmbeddingProvider is beta_module.HashEmbeddingProvider
    import asyncio

    result = asyncio.run(BetaContractHash().embed(["contract"]))
    assert result.vectors
