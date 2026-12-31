"""tau/beta: local sentence-transformers embedding provider (lazy/injectable)."""

from __future__ import annotations

import importlib.util
import math
import threading
from typing import Any

import pytest

from hellen_harness.alpha.public import embedding_provider as alpha_module
from hellen_harness.beta.public import embedding_provider as beta_module
from hellen_harness.beta.public.embedding_provider import (
    EmbeddingBatch,
    EmbeddingDimensionError,
    EmbeddingError,
    EmbeddingModelMismatchError,
    EmbeddingProviderRegistry,
    EmbeddingRequest,
    EmbeddingResult,
    EmbeddingValidationError,
    IEmbeddingProvider,
    LocalEmbeddingConfig,
    LocalEmbeddingDimensionError,
    LocalEmbeddingError,
    LocalEmbeddingProvider,
    LocalEmbeddingResponseError,
    LocalEmbeddingUnavailableError,
    LocalSentenceTransformerConfig,
    LocalSentenceTransformerProvider,
    SentenceTransformerEmbeddingConfig,
    SentenceTransformerEmbeddingProvider,
    resolve_embedding_provider,
)


def _norm(vector: tuple[float, ...]) -> float:
    return math.sqrt(sum(value * value for value in vector))


class FakeModel:
    def __init__(self, dimension: int = 2, *, normalized: bool = True) -> None:
        self.dimension = dimension
        self.normalized = normalized
        self.encode_calls: list[dict[str, Any]] = []
        self.encode_error: Exception | None = None
        self.raw_override: Any | None = None
        self.raw_factory: Any | None = None

    def get_sentence_embedding_dimension(self) -> int:
        return self.dimension

    def encode(
        self,
        texts: list[str],
        normalize_embeddings: bool = True,
        batch_size: int | None = None,
    ) -> Any:
        self.encode_calls.append(
            {
                "texts": list(texts),
                "normalize_embeddings": normalize_embeddings,
                "batch_size": batch_size,
                "thread": threading.get_ident(),
            }
        )
        if self.encode_error is not None:
            raise self.encode_error
        if self.raw_factory is not None:
            return self.raw_factory(list(texts), normalize_embeddings, batch_size)
        if self.raw_override is not None:
            return self.raw_override
        vectors: list[list[float]] = []
        for text in texts:
            if self.dimension == 2:
                raw = [float(len(text) + 1), 1.0]
            else:
                raw = [float((len(text) + index) % 5 + 1) for index in range(self.dimension)]
            if normalize_embeddings:
                norm = math.sqrt(sum(value * value for value in raw))
                raw = [value / norm for value in raw]
            vectors.append(raw)
        return vectors


class NoDimensionModel:
    def __init__(self, vectors: list[list[float]]) -> None:
        self.vectors = vectors
        self.calls: list[list[str]] = []

    def encode(self, texts: list[str], normalize_embeddings: bool = True) -> list[list[float]]:
        del normalize_embeddings
        self.calls.append(list(texts))
        return self.vectors[: len(texts)]


class NumpyLike:
    def __init__(self, values: Any) -> None:
        self._values = values

    def tolist(self) -> Any:
        return self._values


def _config(**overrides: Any) -> LocalEmbeddingConfig:
    values: dict[str, Any] = {
        "model_name": "fake/local-embed",
        "model_id": "local-embed",
        "model_key": "local@local-embed",
        "provider_id": "local",
        "dimension": 2,
        "normalized": True,
        "device": "cpu",
        "batch": 4,
    }
    values.update(overrides)
    return LocalEmbeddingConfig(**values)


def test_local_config_validation_and_defaults() -> None:
    config = LocalEmbeddingConfig(model_name="intfloat/multilingual-e5-base")
    assert config.model_name == "intfloat/multilingual-e5-base"
    assert config.model_id == "intfloat/multilingual-e5-base"
    assert config.model_key == "local@intfloat/multilingual-e5-base"
    assert config.provider_id == "local"
    assert config.dimension is None
    assert config.normalized is True
    assert config.device == "cpu"
    assert config.batch > 0
    assert config.dtype == "float32"
    assert config.modality == "text"
    assert config.to_dict()["model_name"] == config.model_name
    with pytest.raises(ValueError):
        _ = config.spec

    explicit = _config()
    assert explicit.spec.model_key == "local@local-embed"
    assert explicit.spec.dimension == 2
    assert explicit.spec.provider_id == "local"
    assert explicit.spec.model_id == "local-embed"
    assert explicit.spec.normalized is True
    assert LocalSentenceTransformerConfig is LocalEmbeddingConfig
    assert SentenceTransformerEmbeddingConfig is LocalEmbeddingConfig
    assert LocalEmbeddingProvider is LocalSentenceTransformerProvider
    assert SentenceTransformerEmbeddingProvider is LocalSentenceTransformerProvider

    for overrides in (
        {"model_name": ""},
        {"model_name": "bad model"},
        {"provider_id": ""},
        {"provider_id": "bad id"},
        {"model_id": ""},
        {"model_id": "bad id"},
        {"model_key": ""},
        {"model_key": "bad key"},
        {"dimension": 0},
        {"dimension": -1},
        {"dimension": True},
        {"dimension": 1.5},
        {"normalized": "yes"},
        {"normalized": 1},
        {"device": ""},
        {"device": "bad device"},
        {"batch": 0},
        {"batch": True},
        {"dtype": "bogus"},
        {"modality": "bogus"},
        {"max_tokens": 0},
    ):
        values: dict[str, Any] = {
            "model_name": "fake/model",
            "dimension": 2,
        }
        values.update(overrides)
        with pytest.raises(ValueError):
            LocalEmbeddingConfig(**values)


async def test_local_provider_lazy_loader_success_utf8_batch_thread() -> None:
    model = FakeModel(dimension=2)
    loader_calls: list[tuple[Any, ...]] = []

    def loader(model_name: str, device: str | None = None, batch: int | None = None) -> FakeModel:
        loader_calls.append((model_name, device, batch))
        return model

    provider = LocalSentenceTransformerProvider(
        _config(device="cpu", batch=4),
        model_loader=loader,
    )
    assert isinstance(provider, IEmbeddingProvider)
    assert loader_calls == []  # lazy: no load before embed/spec
    assert provider.config.model_key == "local@local-embed"
    assert provider.model_name == "fake/local-embed"
    assert provider.model_id == "local-embed"
    assert provider.model_key == "local@local-embed"
    assert provider.provider_id == "local"
    assert provider.normalized is True
    assert provider.device == "cpu"
    assert provider.batch == 4
    assert provider.dimension == 2
    assert provider.spec.dimension == 2
    assert provider.model_spec == provider.spec
    assert loader_calls == []
    assert repr(provider).startswith("LocalSentenceTransformerProvider(")

    main_thread = threading.get_ident()
    result = await provider.embed(["hello", "привет"])
    assert isinstance(result, EmbeddingResult)
    assert result.model_key == "local@local-embed"
    assert result.provider_id == "local"
    assert result.model_id == "local-embed"
    assert result.dimension == 2
    assert result.normalized is True
    assert result.count == 2
    assert result.vectors[0] != result.vectors[1]
    assert all(math.isfinite(value) for vector in result.vectors for value in vector)
    assert all(math.isclose(_norm(vector), 1.0, abs_tol=1e-9) for vector in result.vectors)
    assert result.embeddings == result.vectors
    assert result.model_spec == provider.spec
    assert loader_calls == [("fake/local-embed", "cpu", 4)]
    assert len(model.encode_calls) == 1
    call = model.encode_calls[0]
    assert call["texts"] == ["hello", "привет"]
    assert call["normalize_embeddings"] is True
    assert call["batch_size"] == 4
    assert call["thread"] != main_thread

    again = await provider.embed(["hello", "привет"])
    assert again.vectors == result.vectors
    assert len(loader_calls) == 1  # model cached
    assert len(model.encode_calls) == 2

    # Empty input does not call encode() when dimension is known.
    before = len(model.encode_calls)
    empty = await provider.embed([])
    assert empty.vectors == ()
    assert empty.dimension == 2
    assert len(model.encode_calls) == before

    # Request/string/batch conveniences.
    via_request = await provider.embed(
        EmbeddingRequest(texts=("hello",), model_key="local@local-embed")
    )
    assert via_request.count == 1
    assert (await provider.embed_batch(EmbeddingBatch(texts=("hello",)))).count == 1
    assert (await provider.embed("hello")).count == 1
    matching = await provider.embed(["hello"], model_key="local@local-embed")
    assert matching.count == 1
    assert (await provider.embed(["hello"], model="local-embed")).count == 1
    assert (await provider.embed(["hello"], model="fake/local-embed")).count == 1
    with pytest.raises(EmbeddingModelMismatchError):
        await provider.embed(["hello"], model_key="other@1")
    with pytest.raises(EmbeddingModelMismatchError):
        await provider.embed(EmbeddingRequest(texts=("hello",), model_key="other@1"))
    with pytest.raises(EmbeddingModelMismatchError):
        await provider.embed(EmbeddingRequest(texts=("hello",), modality="image"))


async def test_local_provider_loader_forms_and_dimension_optional() -> None:
    model = FakeModel(dimension=3)
    loader = lambda: model  # noqa: E731
    provider = LocalSentenceTransformerProvider(
        _config(dimension=None, model_key="local@dim-optional"),
        model_loader=loader,
    )
    assert provider.dimension is None
    # spec triggers lazy load and discovers dimension from the model.
    assert provider.spec.dimension == 3
    result = await provider.embed(["a", "b"])
    assert result.dimension == 3
    assert result.count == 2
    assert len(model.encode_calls) == 1

    captured: dict[str, Any] = {}

    def loader_kwargs(**kwargs: Any) -> FakeModel:
        captured.update(kwargs)
        return model

    provider_kwargs = LocalSentenceTransformerProvider(
        _config(dimension=3),
        model_loader=loader_kwargs,
    )
    assert (await provider_kwargs.embed(["x"])).dimension == 3
    assert captured["model_name"] == "fake/local-embed"

    varargs_calls: list[Any] = []

    def loader_varargs(*args: Any, **kwargs: Any) -> FakeModel:
        varargs_calls.append((args, kwargs))
        return model

    provider_varargs = LocalSentenceTransformerProvider(
        _config(dimension=3),
        model_loader=loader_varargs,
    )
    assert (await provider_varargs.embed(["x"])).dimension == 3
    assert varargs_calls and varargs_calls[0][0] == ("fake/local-embed",)

    no_dim_model = NoDimensionModel([[1.0, 0.0, 0.0], [0.0, 1.0, 0.0]])
    provider_no_dim = LocalSentenceTransformerProvider(
        _config(dimension=None),
        model_loader=lambda: no_dim_model,
    )
    result_no_dim = await provider_no_dim.embed(["a", "b"])
    assert result_no_dim.dimension == 3
    assert provider_no_dim.spec.dimension == 3
    assert no_dim_model.calls == [["a", "b"]]

    # Empty texts with unknown dimension still resolves model metadata, no encode.
    empty_dim_model = FakeModel(dimension=4)
    empty_provider = LocalSentenceTransformerProvider(
        _config(dimension=None),
        model_loader=lambda: empty_dim_model,
    )
    empty = await empty_provider.embed([])
    assert empty.vectors == ()
    assert empty.dimension == 4
    assert empty_dim_model.encode_calls == []


async def test_local_provider_normalized_false_and_embeddings_validation() -> None:
    model = FakeModel(dimension=2, normalized=False)
    provider = LocalSentenceTransformerProvider(
        _config(normalized=False),
        model_loader=lambda: model,
    )
    result = await provider.embed(["abcd"])
    assert result.normalized is False
    assert model.encode_calls[0]["normalize_embeddings"] is False
    assert _norm(result.vectors[0]) != pytest.approx(1.0)
    assert result.vectors[0] == pytest.approx((5.0, 1.0))

    unnormalized_model = FakeModel(dimension=2)
    unnormalized_model.raw_override = [[3.0, 4.0]]
    strict_provider = LocalSentenceTransformerProvider(
        _config(normalized=True),
        model_loader=lambda: unnormalized_model,
    )
    with pytest.raises(EmbeddingValidationError):
        await strict_provider.embed(["x"])

    numpy_provider = LocalSentenceTransformerProvider(
        _config(dimension=2),
        model_loader=lambda: type(
            "NumpyModel",
            (),
            {"encode": lambda self, texts, normalize_embeddings=True: NumpyLike([[1.0, 0.0]])},
        )(),
    )
    numpy_result = await numpy_provider.embed(["x"])
    assert numpy_result.vectors == ((1.0, 0.0),)


async def test_local_provider_output_validation_dimension_fail_closed() -> None:
    mismatch = FakeModel(dimension=2)
    mismatch.raw_override = [[1.0, 0.0, 0.0]]
    provider = LocalSentenceTransformerProvider(
        _config(dimension=2),
        model_loader=lambda: mismatch,
    )
    with pytest.raises(LocalEmbeddingDimensionError) as exc_info:
        await provider.embed(["x"])
    assert isinstance(exc_info.value, EmbeddingDimensionError)
    assert "dimension mismatch" in str(exc_info.value).lower()
    assert "expected 2" in str(exc_info.value)

    count_model = FakeModel(dimension=2)
    count_model.raw_override = [[1.0, 0.0]]
    provider_count = LocalSentenceTransformerProvider(
        _config(dimension=2),
        model_loader=lambda: count_model,
    )
    with pytest.raises(LocalEmbeddingResponseError) as count_exc:
        await provider_count.embed(["a", "b"])
    assert "count mismatch" in str(count_exc.value)

    for raw in (
        [[math.nan, 0.0]],
        [[math.inf, 0.0]],
        [[True, 0.0]],
        ["not-a-vector"],
        [["1", "0"]],
    ):
        bad_model = FakeModel(dimension=2)
        bad_model.raw_override = raw
        bad_provider = LocalSentenceTransformerProvider(
            _config(dimension=2),
            model_loader=lambda bad_model=bad_model: bad_model,
        )
        with pytest.raises((LocalEmbeddingResponseError, EmbeddingValidationError)):
            await bad_provider.embed(["x"])

    encode_error = FakeModel(dimension=2)
    encode_error.encode_error = RuntimeError("encode exploded")
    error_provider = LocalSentenceTransformerProvider(
        _config(dimension=2),
        model_loader=lambda: encode_error,
    )
    with pytest.raises(LocalEmbeddingResponseError) as encode_exc:
        await error_provider.embed(["x"])
    assert "encode exploded" in str(encode_exc.value)

    no_encode = type("NoEncode", (), {})()
    no_encode_provider = LocalSentenceTransformerProvider(
        _config(dimension=2),
        model_loader=lambda: no_encode,
    )
    with pytest.raises(LocalEmbeddingError):
        await no_encode_provider.embed(["x"])


async def test_local_provider_loader_errors_and_lazy_optional_import(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    def failing_loader() -> Any:
        raise RuntimeError("model load boom")

    provider = LocalSentenceTransformerProvider(
        _config(),
        model_loader=failing_loader,
    )
    with pytest.raises(LocalEmbeddingUnavailableError) as exc_info:
        await provider.embed(["x"])
    assert isinstance(exc_info.value, EmbeddingError)
    assert isinstance(exc_info.value, ValueError)
    assert isinstance(exc_info.value, RuntimeError)
    assert "model load boom" in str(exc_info.value)
    assert "fake/local-embed" in str(exc_info.value)

    none_provider = LocalSentenceTransformerProvider(
        _config(),
        model_loader=lambda: None,
    )
    with pytest.raises(LocalEmbeddingUnavailableError) as none_exc:
        await none_provider.embed(["x"])
    assert "returned None" in str(none_exc.value)

    # Default loader lazy-imports sentence_transformers only on first use.
    import_calls: list[str] = []

    def failed_import(name: str) -> Any:
        import_calls.append(name)
        raise ImportError("sentence_transformers missing")

    monkeypatch.setattr(importlib, "import_module", failed_import)
    default_provider = LocalSentenceTransformerProvider(
        LocalEmbeddingConfig(model_name="fake/model", dimension=2)
    )
    assert import_calls == []  # lazy: constructing/spec doesn't import
    assert default_provider.spec.dimension == 2
    assert import_calls == []
    with pytest.raises(LocalEmbeddingUnavailableError) as missing_exc:
        await default_provider.embed(["x"])
    assert "sentence_transformers is not installed" in str(missing_exc.value)
    assert import_calls == ["sentence_transformers"]


def test_local_provider_registry_and_contract_exports() -> None:
    model = FakeModel(dimension=2)
    provider = LocalSentenceTransformerProvider(
        _config(dimension=2, model_key="local@registry"),
        model_loader=lambda: model,
    )
    assert isinstance(provider, IEmbeddingProvider)
    registry = EmbeddingProviderRegistry(include_hash=False)
    registry.register(provider)
    assert registry.resolve("local@registry") is provider
    assert resolve_embedding_provider("local@registry", registry=registry) is provider

    from hellen_harness.alpha.public import (
        LocalEmbeddingConfig as AlphaConfig,
    )
    from hellen_harness.alpha.public import (
        LocalSentenceTransformerProvider as AlphaProvider,
    )
    from hellen_harness.beta.public import LocalEmbeddingConfig as PublicConfig
    from hellen_harness.beta.public import (
        LocalSentenceTransformerProvider as PublicProvider,
    )
    from hellen_harness.psi.contracts.alpha import (
        LocalEmbeddingConfig as AlphaContractConfig,
    )
    from hellen_harness.psi.contracts.beta import (
        LocalEmbeddingConfig as BetaContractConfig,
    )
    from hellen_harness.psi.contracts.beta import (
        LocalSentenceTransformerProvider as BetaContractProvider,
    )

    assert (
        AlphaConfig
        is LocalEmbeddingConfig
        is PublicConfig
        is AlphaContractConfig
        is BetaContractConfig
    )
    assert (
        AlphaProvider is LocalSentenceTransformerProvider is PublicProvider is BetaContractProvider
    )
    assert alpha_module.LocalEmbeddingConfig is beta_module.LocalEmbeddingConfig


@pytest.mark.skipif(
    importlib.util.find_spec("sentence_transformers") is None,
    reason="sentence_transformers not installed (optional dependency)",
)
def test_real_sentence_transformers_optional_skip_marker() -> None:
    # Real model loading is optional/opt-in (may download weights); the
    # injectable loader above covers adapter behavior without the dependency.
    pytest.skip("real sentence-transformers model smoke is opt-in")
