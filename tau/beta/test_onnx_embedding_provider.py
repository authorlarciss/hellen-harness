"""tau/beta: optional ONNX Runtime embedding provider (lazy/injectable, no torch)."""

from __future__ import annotations

import importlib
import importlib.util
import math
import threading
from pathlib import Path
from typing import Any

import pytest

from hellen_harness.alpha.public import embedding_provider as alpha_module
from hellen_harness.beta.public import embedding_provider as beta_module
from hellen_harness.beta.public.embedding_provider import (
    EmbeddingBatch,
    EmbeddingDimensionError,
    EmbeddingModelMismatchError,
    EmbeddingProviderRegistry,
    EmbeddingRequest,
    EmbeddingResult,
    EmbeddingValidationError,
    IEmbeddingProvider,
    LocalEmbeddingUnavailableError,
    OnnxEmbeddingConfig,
    OnnxEmbeddingDimensionError,
    OnnxEmbeddingError,
    OnnxEmbeddingProvider,
    OnnxEmbeddingResponseError,
    OnnxEmbeddingUnavailableError,
    resolve_embedding_provider,
)


def _norm(vector: tuple[float, ...]) -> float:
    return math.sqrt(sum(value * value for value in vector))


class FakeEncoding:
    def __init__(
        self,
        ids: list[int],
        attention_mask: list[int] | None = None,
        type_ids: list[int] | None = None,
    ) -> None:
        self.ids = ids
        self.attention_mask = attention_mask if attention_mask is not None else [1] * len(ids)
        self.type_ids = type_ids


class WordTokenizer:
    pad_token_id = 0

    def __init__(self, mapping: dict[str, int] | None = None) -> None:
        self.mapping = mapping or {
            "a": 1,
            "b": 2,
            "c": 3,
            "hello": 1,
            "world": 2,
            "привет": 1,
            "мир": 2,
        }
        self.calls: list[list[str]] = []
        self.error: Exception | None = None
        self.raw_override: Any | None = None

    def encode_batch(self, texts: list[str]) -> Any:
        self.calls.append(list(texts))
        if self.error is not None:
            raise self.error
        if self.raw_override is not None:
            return self.raw_override
        encodings: list[FakeEncoding] = []
        for text in texts:
            ids = [self.mapping.get(token, 1) for token in text.split() if token]
            encodings.append(FakeEncoding(ids))
        return encodings


class TableSession:
    def __init__(
        self,
        input_names: dict[str, str] | None = None,
        *,
        table: dict[int, list[float]] | None = None,
        output_name: str = "last_hidden_state",
        dimension: int | None = None,
    ) -> None:
        self.input_names = input_names or {
            "input_ids": "input_ids",
            "attention_mask": "attention_mask",
        }
        self.table = table or {
            0: [0.0, 0.0],
            1: [3.0, 0.0],
            2: [0.0, 4.0],
            3: [1.0, 1.0],
        }
        self.output_name = output_name
        self.dimension = dimension
        self.calls: list[dict[str, Any]] = []
        self.error: Exception | None = None
        self.raw_override: Any | None = None
        self.raw_factory: Any | None = None
        self.threads: list[int] = []

    def run(self, output_names: list[str], input_feed: dict[str, Any]) -> Any:
        self.calls.append(
            {
                "output_names": list(output_names),
                "feed": {key: [list(row) for row in value] for key, value in input_feed.items()},
            }
        )
        self.threads.append(threading.get_ident())
        if self.error is not None:
            raise self.error
        if self.raw_factory is not None:
            return self.raw_factory(output_names, input_feed)
        if self.raw_override is not None:
            return self.raw_override
        ids = input_feed[self.input_names["input_ids"]]
        output = []
        for row in ids:
            output.append(
                [list(self.table.get(int(token_id), [float(token_id), 1.0])) for token_id in row]
            )
        return [output]


def _config(**overrides: Any) -> OnnxEmbeddingConfig:
    values: dict[str, Any] = {
        "model_path": "/models/fake.onnx",
        "model_id": "fake-onnx",
        "model_key": "onnx@fake-onnx",
        "provider_id": "onnx",
        "dimension": 2,
        "normalized": True,
        "max_tokens": 16,
        "batch": 4,
    }
    values.update(overrides)
    return OnnxEmbeddingConfig(**values)


def _provider(
    *,
    config: OnnxEmbeddingConfig | None = None,
    session: TableSession | None = None,
    tokenizer: WordTokenizer | None = None,
    **config_overrides: Any,
) -> tuple[OnnxEmbeddingProvider, TableSession, WordTokenizer, list[Any], list[Any]]:
    selected_config = config or _config(**config_overrides)
    fake_session = session or TableSession(
        {
            "input_ids": selected_config.input_ids_name,
            "attention_mask": selected_config.attention_mask_name,
            **(
                {"token_type_ids": selected_config.token_type_ids_name}
                if selected_config.token_type_ids_name is not None
                else {}
            ),
        },
        output_name=selected_config.output_name,
    )
    fake_tokenizer = tokenizer or WordTokenizer()
    session_calls: list[Any] = []
    tokenizer_calls: list[Any] = []

    def session_loader(cfg: OnnxEmbeddingConfig) -> TableSession:
        session_calls.append(cfg)
        return fake_session

    def tokenizer_loader(cfg: OnnxEmbeddingConfig) -> WordTokenizer:
        tokenizer_calls.append(cfg)
        return fake_tokenizer

    provider = OnnxEmbeddingProvider(
        selected_config,
        session_loader=session_loader,
        tokenizer_loader=tokenizer_loader,
    )
    return provider, fake_session, fake_tokenizer, session_calls, tokenizer_calls


def test_onnx_config_defaults_validation_mapping_and_repr() -> None:
    default = OnnxEmbeddingConfig(model_path="/models/e5.onnx")
    assert default.provider_id == "onnx"
    assert default.model_id == "/models/e5.onnx"
    assert default.model_key == "onnx@/models/e5.onnx"
    assert default.dimension is None
    assert default.normalized is True
    assert default.max_tokens > 0
    assert default.batch > 0
    assert default.pooling == "mean"
    assert default.output_name == "last_hidden_state"
    assert default.tokenizer_path is None
    assert default.to_dict()["input_names"] == {
        "input_ids": "input_ids",
        "attention_mask": "attention_mask",
    }
    assert default.input_ids_name == "input_ids"
    assert default.attention_mask_name == "attention_mask"
    assert default.token_type_ids_name is None
    with pytest.raises(EmbeddingValidationError):
        _ = default.spec

    explicit = _config(
        input_names={
            "input_ids": "ids_in",
            "attention_mask": "mask_in",
            "token_type_ids": "types_in",
        },
        tokenizer_path="/models/tokenizer.json",
        dtype="float32",
    )
    assert explicit.spec.model_key == "onnx@fake-onnx"
    assert explicit.spec.dimension == 2
    assert explicit.input_ids_name == "ids_in"
    assert explicit.attention_mask_name == "mask_in"
    assert explicit.token_type_ids_name == "types_in"
    assert explicit.to_dict()["input_names"] == {
        "input_ids": "ids_in",
        "attention_mask": "mask_in",
        "token_type_ids": "types_in",
    }
    assert explicit.to_dict()["tokenizer_path"] == "/models/tokenizer.json"
    positional = _config(input_names=("x_ids", "x_mask", "x_types"))
    assert positional.input_ids_name == "x_ids"
    assert positional.attention_mask_name == "x_mask"
    assert positional.token_type_ids_name == "x_types"
    logical_sequence = _config(input_names=("input_ids", "attention_mask"))
    assert logical_sequence.input_ids_name == "input_ids"

    invalid_overrides: list[dict[str, Any]] = [
        {"model_path": ""},
        {"model_path": " bad"},
        {"model_path": 1},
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
        {"max_tokens": 0},
        {"max_tokens": True},
        {"batch": 0},
        {"batch": True},
        {"output_name": ""},
        {"output_name": "bad name"},
        {"pooling": "max"},
        {"pooling": ""},
        {"tokenizer_path": ""},
        {"tokenizer_path": 1},
        {"dtype": "bogus"},
        {"modality": "bogus"},
        {"input_names": {}},
        {"input_names": {"foo": "ids"}},
        {"input_names": {"input_ids": "ids"}},
        {"input_names": {"input_ids": "ids", "attention_mask": "mask", "ids": "other"}},
        {"input_names": ("only",)},
        {"input_names": ("a", "b", "c", "d")},
        {"input_names": ("", "mask")},
        {"input_names": "input_ids"},
        {"input_names": 123},
    ]
    for overrides in invalid_overrides:
        values: dict[str, Any] = {
            "model_path": "/models/fake.onnx",
            "dimension": 2,
        }
        values.update(overrides)
        with pytest.raises((EmbeddingValidationError, ValueError)):
            OnnxEmbeddingConfig(**values)


async def test_onnx_provider_lazy_success_batch_unicode_dimension_and_pooling() -> None:
    provider, session, tokenizer, session_calls, tokenizer_calls = _provider()
    assert isinstance(provider, IEmbeddingProvider)
    assert session_calls == []
    assert tokenizer_calls == []
    assert provider.config.model_key == "onnx@fake-onnx"
    assert provider.model_key == "onnx@fake-onnx"
    assert provider.model_id == "fake-onnx"
    assert provider.provider_id == "onnx"
    assert provider.model_path == "/models/fake.onnx"
    assert provider.dimension == 2
    assert provider.normalized is True
    assert provider.batch == 4
    assert provider.max_tokens == 16
    assert provider.pooling == "mean"
    assert provider.output_name == "last_hidden_state"
    assert provider.spec == provider.config.spec
    assert session_calls == []
    assert tokenizer_calls == []
    main_thread = threading.get_ident()

    result = await provider.embed(["a b", "a"])
    assert isinstance(result, EmbeddingResult)
    assert result.model_key == "onnx@fake-onnx"
    assert result.provider_id == "onnx"
    assert result.model_id == "fake-onnx"
    assert result.dimension == 2
    assert result.normalized is True
    assert result.count == 2
    assert result.vectors[0] == pytest.approx((0.6, 0.8))
    assert result.vectors[1] == pytest.approx((1.0, 0.0))
    assert all(math.isclose(_norm(vector), 1.0, abs_tol=1e-9) for vector in result.vectors)
    assert result.embeddings == result.vectors
    assert result.model_spec == provider.spec
    assert len(session_calls) == 1
    assert len(tokenizer_calls) == 1
    assert session.threads[-1] != main_thread
    call = session.calls[0]
    assert call["output_names"] == ["last_hidden_state"]
    assert call["feed"]["input_ids"] == [[1, 2], [1, 0]]
    assert call["feed"]["attention_mask"] == [[1, 1], [1, 0]]
    assert tokenizer.calls == [["a b", "a"]]

    again = await provider.embed(["a b", "a"])
    assert again.vectors == result.vectors
    assert len(session_calls) == 1
    assert len(tokenizer_calls) == 1
    assert len(session.calls) == 2

    before_calls = len(session.calls)
    empty = await provider.embed([])
    assert empty.vectors == ()
    assert empty.dimension == 2
    assert empty.model_key == "onnx@fake-onnx"
    assert len(session.calls) == before_calls

    unicode_result = await provider.embed(["привет мир"])
    assert unicode_result.count == 1
    assert unicode_result.vectors[0] == pytest.approx((0.6, 0.8))
    assert tokenizer.calls[-1] == ["привет мир"]

    cls_provider, cls_session, _, _, _ = _provider(
        config=_config(pooling="cls"),
    )
    cls_result = await cls_provider.embed(["a b"])
    assert cls_result.vectors[0] == pytest.approx((1.0, 0.0))
    assert cls_session.calls[0]["feed"]["input_ids"] == [[1, 2]]

    raw_provider, _, _, _, _ = _provider(
        config=_config(normalized=False),
    )
    raw_result = await raw_provider.embed(["a b"])
    assert raw_result.normalized is False
    assert raw_result.vectors[0] == pytest.approx((1.5, 2.0))

    batch_provider, batch_session, batch_tokenizer, _, _ = _provider(
        config=_config(batch=1),
    )
    batched = await batch_provider.embed(["a", "b", "a b"])
    assert batched.count == 3
    assert len(batch_session.calls) == 3
    assert len(batch_tokenizer.calls) == 3

    custom_provider, custom_session, _, _, _ = _provider(
        config=_config(
            batch=2,
            input_names={
                "input_ids": "ids_in",
                "attention_mask": "mask_in",
                "token_type_ids": "types_in",
            },
            output_name="token_embeddings",
        ),
    )
    custom_result = await custom_provider.embed(["a b", "a"])
    assert custom_result.count == 2
    assert custom_session.calls[0]["output_names"] == ["token_embeddings"]
    assert set(custom_session.calls[0]["feed"]) == {
        "ids_in",
        "mask_in",
        "types_in",
    }
    assert custom_session.calls[0]["feed"]["types_in"] == [[0, 0], [0, 0]]


async def test_onnx_dimension_inference_request_model_mismatch_and_errors() -> None:
    inferred_config = _config(dimension=None)
    fake_session = TableSession(dimension=None)
    provider, session, _, session_calls, _ = _provider(
        config=inferred_config,
        session=fake_session,
    )
    assert provider.dimension is None
    assert session_calls == []
    with pytest.raises(OnnxEmbeddingError, match="dimension"):
        _ = provider.spec
    assert len(session_calls) == 1
    result = await provider.embed(["a b"])
    assert result.dimension == 2
    assert provider.spec.dimension == 2
    assert provider.dimension == 2
    assert len(session_calls) == 1
    with pytest.raises(EmbeddingModelMismatchError):
        await provider.embed(["a"], model_key="onnx@other")
    with pytest.raises(EmbeddingModelMismatchError):
        await provider.embed(["a"], model_key="other@fake")
    accepted = await provider.embed(["a"], model_key="onnx@fake-onnx")
    assert accepted.count == 1
    accepted_id = await provider.embed(["a"], model_key="fake-onnx")
    assert accepted_id.count == 1
    with pytest.raises(EmbeddingModelMismatchError):
        await provider.embed(EmbeddingRequest(texts=("a",), modality="image"))
    with pytest.raises(EmbeddingValidationError):
        await provider.embed(["\ud800"])
    with pytest.raises(EmbeddingValidationError):
        await provider.embed(b"bytes")  # type: ignore[arg-type]

    request_result = await provider.embed_request(
        EmbeddingRequest(texts=("a", "b"), model_key="onnx@fake-onnx")
    )
    assert request_result.count == 2
    batch_result = await provider.embed_batch(
        EmbeddingBatch(texts=("a b",), model_key="onnx@fake-onnx")
    )
    assert batch_result.count == 1
    assert (await provider.embed_many(EmbeddingBatch(texts=("a",)))).count == 1

    # Session-provided dimension allows spec inference without tokenizer run.
    dimension_session = TableSession(dimension=2)
    dim_provider, _, dim_tokenizer, dim_calls, tok_calls = _provider(
        config=_config(dimension=None),
        session=dimension_session,
    )
    assert dim_provider.spec.dimension == 2
    assert len(dim_calls) == 1
    assert tok_calls == []
    dim_provider_tokenizer = dim_tokenizer
    assert isinstance(dim_provider_tokenizer, WordTokenizer)
    assert dim_provider_tokenizer.calls == []


async def test_onnx_loader_errors_and_default_missing_optional_dependency(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    class RaisingSessionLoader:
        def __call__(self, config: OnnxEmbeddingConfig) -> Any:
            raise RuntimeError(f"boom {config.model_path}")

    class NoneSessionLoader:
        def __call__(self) -> Any:
            return None

    provider = OnnxEmbeddingProvider(
        _config(),
        session_loader=RaisingSessionLoader(),
        tokenizer_loader=WordTokenizer,
    )
    with pytest.raises(OnnxEmbeddingUnavailableError, match="boom"):
        await provider.embed(["a"])
    provider_none = OnnxEmbeddingProvider(
        _config(),
        session_loader=NoneSessionLoader(),
        tokenizer_loader=WordTokenizer,
    )
    with pytest.raises(OnnxEmbeddingUnavailableError, match="None"):
        await provider_none.embed(["a"])

    class BadSession:
        pass

    provider_bad = OnnxEmbeddingProvider(
        _config(),
        session_loader=lambda: BadSession(),
        tokenizer_loader=WordTokenizer,
    )
    with pytest.raises(OnnxEmbeddingUnavailableError, match="run"):
        await provider_bad.embed(["a"])

    class RaisingTokenizerLoader:
        def __call__(self) -> Any:
            raise RuntimeError("tokenizer boom")

    provider_tok = OnnxEmbeddingProvider(
        _config(),
        session_loader=lambda: TableSession(),
        tokenizer_loader=RaisingTokenizerLoader(),
    )
    with pytest.raises(OnnxEmbeddingUnavailableError, match="tokenizer boom"):
        await provider_tok.embed(["a"])

    provider_tok_none = OnnxEmbeddingProvider(
        _config(),
        session_loader=lambda: TableSession(),
        tokenizer_loader=lambda: None,
    )
    with pytest.raises(OnnxEmbeddingUnavailableError, match="None"):
        await provider_tok_none.embed(["a"])

    provider_tok_bad = OnnxEmbeddingProvider(
        _config(),
        session_loader=lambda: TableSession(),
        tokenizer_loader=lambda: object(),
    )
    with pytest.raises(OnnxEmbeddingUnavailableError, match="encode_batch"):
        await provider_tok_bad.embed(["a"])

    with pytest.raises(EmbeddingValidationError):
        OnnxEmbeddingProvider(_config(), session_loader="not-callable")  # type: ignore[arg-type]
    with pytest.raises(EmbeddingValidationError):
        OnnxEmbeddingProvider(_config(), tokenizer_loader=123)  # type: ignore[arg-type]
    with pytest.raises(EmbeddingValidationError, match="model_path"):
        OnnxEmbeddingProvider()

    original_import = importlib.import_module

    def deny_onnxruntime(name: str, package: str | None = None) -> Any:
        if name == "onnxruntime":
            raise ImportError("onnxruntime missing")
        return original_import(name, package)

    monkeypatch.setattr(importlib, "import_module", deny_onnxruntime)
    default_provider = OnnxEmbeddingProvider(_config())
    with pytest.raises(OnnxEmbeddingUnavailableError, match="onnxruntime"):
        await default_provider.embed(["a"])

    def deny_tokenizers(name: str, package: str | None = None) -> Any:
        if name == "tokenizers":
            raise ImportError("tokenizers missing")
        return original_import(name, package)

    monkeypatch.setattr(importlib, "import_module", deny_tokenizers)
    no_tok_provider = OnnxEmbeddingProvider(
        _config(),
        session_loader=lambda: TableSession(),
    )
    with pytest.raises(OnnxEmbeddingUnavailableError, match="tokenizers"):
        await no_tok_provider.embed(["a"])


async def test_onnx_loader_injection_forms_and_override_validation() -> None:
    fake_session = TableSession()
    fake_tokenizer = WordTokenizer()
    calls: list[str] = []

    def zero_arg_session() -> TableSession:
        calls.append("session-zero")
        return fake_session

    def path_tokenizer(tokenizer_path: str) -> WordTokenizer:
        calls.append(f"tokenizer:{tokenizer_path}")
        return fake_tokenizer

    provider = OnnxEmbeddingProvider(
        _config(tokenizer_path="/models/tokenizer.json"),
        session_loader=zero_arg_session,
        tokenizer_loader=path_tokenizer,
    )
    result = await provider.embed(["a"])
    assert result.count == 1
    assert calls == ["session-zero", "tokenizer:/models/tokenizer.json"]

    provider_fields = OnnxEmbeddingProvider(
        model_path="/models/direct.onnx",
        model_id="direct",
        model_key="onnx@direct",
        dimension=2,
        normalized=False,
        max_tokens=8,
        batch=2,
        input_names={"input_ids": "ids", "attention_mask": "mask"},
        output_name="sentence_embedding",
        pooling="cls",
        tokenizer_path="/models/direct.json",
        session_loader=lambda: TableSession(
            {"input_ids": "ids", "attention_mask": "mask"},
            output_name="sentence_embedding",
        ),
        tokenizer_loader=lambda: WordTokenizer(),
    )
    assert provider_fields.model_key == "onnx@direct"
    assert provider_fields.config.pooling == "cls"
    with pytest.raises(EmbeddingValidationError):
        OnnxEmbeddingProvider(_config(), model_path="/models/other.onnx")
    with pytest.raises(EmbeddingValidationError):
        OnnxEmbeddingProvider(_config(), pooling="cls")


async def test_onnx_tokenizer_session_output_fail_closed_errors() -> None:
    provider, session, tokenizer, _, _ = _provider()

    # Tokenizer errors / malformed outputs.
    tokenizer.error = RuntimeError("tokenizer exploded")
    with pytest.raises(OnnxEmbeddingResponseError, match="tokenizer exploded"):
        await provider.embed(["a"])

    tokenizer.error = None
    tokenizer.raw_override = [FakeEncoding([1])]
    with pytest.raises(OnnxEmbeddingResponseError, match="batch count"):
        await provider.embed(["a", "b"])

    tokenizer.raw_override = [FakeEncoding([])]
    with pytest.raises(OnnxEmbeddingResponseError, match="empty"):
        await provider.embed(["a"])

    tokenizer.raw_override = [{"input_ids": [1], "attention_mask": [1, 0]}]
    with pytest.raises(OnnxEmbeddingResponseError, match="attention_mask length"):
        await provider.embed(["a"])

    tokenizer.raw_override = [{"input_ids": [-1], "attention_mask": [1]}]
    with pytest.raises(OnnxEmbeddingResponseError, match="non-negative"):
        await provider.embed(["a"])

    tokenizer.raw_override = [{"input_ids": [1], "attention_mask": [2]}]
    with pytest.raises(OnnxEmbeddingResponseError, match="0/1"):
        await provider.embed(["a"])

    tokenizer.raw_override = [{"input_ids": [1.5], "attention_mask": [1]}]
    with pytest.raises(OnnxEmbeddingResponseError, match="non-negative"):
        await provider.embed(["a"])

    tokenizer.raw_override = [
        {"input_ids": [[1]], "attention_mask": [[1]]},
    ]
    with pytest.raises(OnnxEmbeddingResponseError):
        await provider.embed(["a"])

    tokenizer.raw_override = {
        "input_ids": [[1, 2]],
        "attention_mask": [[1, 1]],
    }
    dict_result = await provider.embed(["a b"])
    assert dict_result.count == 1
    tokenizer.raw_override = None

    # Session errors / malformed tensor shapes and values.
    session.error = RuntimeError("session exploded")
    with pytest.raises(OnnxEmbeddingResponseError, match="session exploded"):
        await provider.embed(["a"])
    session.error = None

    session.raw_override = [[[1.0, 2.0]]]
    with pytest.raises(OnnxEmbeddingResponseError, match="count mismatch"):
        await provider.embed(["a", "b"])
    session.raw_override = [[1.0, 2.0]]
    with pytest.raises(OnnxEmbeddingResponseError, match="rank-3"):
        await provider.embed(["a"])
    session.raw_override = [[[1.0, 2.0], [3.0, 4.0]]]
    with pytest.raises(OnnxEmbeddingResponseError, match="sequence length mismatch"):
        await provider.embed(["a"])
    session.raw_override = [[[math.nan, 2.0]]]
    with pytest.raises(OnnxEmbeddingResponseError, match="finite"):
        await provider.embed(["a"])
    session.raw_override = [[[1.0, 2.0], [3.0, 4.0]]]
    with pytest.raises(OnnxEmbeddingResponseError, match="length mismatch"):
        await provider.embed(["a"])
    session.raw_override = [[[0.0, 0.0]]]
    with pytest.raises(OnnxEmbeddingResponseError, match="non-zero"):
        await provider.embed(["a"])
    session.raw_override = [[[1.0, 2.0, 3.0]]]
    with pytest.raises(OnnxEmbeddingDimensionError, match="dimension mismatch"):
        await provider.embed(["a"])
    session.raw_override = [[[True, 2.0]]]
    with pytest.raises(OnnxEmbeddingResponseError, match="number"):
        await provider.embed(["a"])
    session.raw_override = [[[[]]]]
    with pytest.raises(OnnxEmbeddingResponseError, match="hidden dimension"):
        await provider.embed(["a"])
    session.raw_override = {"wrong": [[[1.0, 2.0]]]}
    with pytest.raises(OnnxEmbeddingResponseError, match="output mapping"):
        await provider.embed(["a"])
    session.raw_override = [[[[1.0, 2.0]]], [[[3.0, 4.0]]]]
    with pytest.raises(OnnxEmbeddingResponseError, match="exactly one"):
        await provider.embed(["a"])
    session.raw_override = None

    # Direct 3D tensor output is also accepted (not wrapped in output list).
    session.raw_factory = lambda output_names, feed: [[[3.0, 0.0]]]
    direct = await provider.embed(["a"])
    assert direct.vectors[0] == pytest.approx((1.0, 0.0))
    session.raw_factory = None

    # Mean pooling requires unmasked token; CLS requires first unmasked token.
    cls_provider, cls_session, _, _, _ = _provider(config=_config(pooling="cls"))
    cls_session.raw_factory = lambda output_names, feed: [[[3.0, 0.0]]]
    cls_tokenizer = WordTokenizer()
    cls_provider = OnnxEmbeddingProvider(
        _config(pooling="cls"),
        session_loader=lambda: cls_session,
        tokenizer_loader=lambda: cls_tokenizer,
    )
    cls_tokenizer.raw_override = [
        {"input_ids": [1], "attention_mask": [0]},
    ]
    with pytest.raises(OnnxEmbeddingResponseError, match="first token"):
        await cls_provider.embed(["a"])

    mean_provider, mean_session, _, _, _ = _provider()
    mean_tokenizer = WordTokenizer()
    mean_provider = OnnxEmbeddingProvider(
        _config(),
        session_loader=lambda: mean_session,
        tokenizer_loader=lambda: mean_tokenizer,
    )
    mean_tokenizer.raw_override = [{"input_ids": [1], "attention_mask": [0]}]
    with pytest.raises(OnnxEmbeddingResponseError, match="mean pooling"):
        await mean_provider.embed(["a"])


async def test_onnx_registry_exports_and_config_spec_conflict() -> None:
    provider, _, _, _, _ = _provider()
    registry = EmbeddingProviderRegistry(providers=[provider], include_hash=True)
    assert registry.get("onnx@fake-onnx") is provider
    assert resolve_embedding_provider("onnx@fake-onnx", registry=registry) is provider
    with pytest.raises(ValueError):
        registry.register(OnnxEmbeddingProvider(_config(dimension=3, model_key="onnx@fake-onnx")))
    assert "onnx@fake-onnx" in registry

    from hellen_harness.alpha.public import OnnxEmbeddingConfig as AlphaConfig
    from hellen_harness.alpha.public import OnnxEmbeddingProvider as AlphaProvider
    from hellen_harness.beta.public import OnnxEmbeddingConfig as PublicConfig
    from hellen_harness.beta.public import OnnxEmbeddingProvider as PublicProvider
    from hellen_harness.psi.contracts.alpha import (
        OnnxEmbeddingConfig as ContractConfig,
    )
    from hellen_harness.psi.contracts.alpha import (
        OnnxEmbeddingProvider as ContractProvider,
    )

    assert AlphaConfig is PublicConfig is ContractConfig is OnnxEmbeddingConfig
    assert AlphaProvider is PublicProvider is ContractProvider is OnnxEmbeddingProvider
    assert alpha_module.OnnxEmbeddingError is beta_module.OnnxEmbeddingError
    assert alpha_module.OnnxEmbeddingUnavailableError is OnnxEmbeddingUnavailableError
    assert issubclass(OnnxEmbeddingError, ValueError)
    assert issubclass(OnnxEmbeddingUnavailableError, RuntimeError)
    assert issubclass(OnnxEmbeddingResponseError, ValueError)
    assert issubclass(OnnxEmbeddingDimensionError, EmbeddingDimensionError)
    assert not issubclass(OnnxEmbeddingError, LocalEmbeddingUnavailableError)
    assert "OnnxEmbeddingProvider" in alpha_module.__all__
    assert "OnnxEmbeddingConfig" in beta_module.__all__


@pytest.mark.skipif(
    importlib.util.find_spec("onnxruntime") is None,
    reason="onnxruntime optional dependency unavailable",
)
async def test_onnx_real_runtime_loader_missing_model_fails_closed(tmp_path: Any) -> None:
    missing = tmp_path / "missing.onnx"
    provider = OnnxEmbeddingProvider(OnnxEmbeddingConfig(model_path=str(missing), dimension=2))
    with pytest.raises(OnnxEmbeddingUnavailableError, match="model file not found"):
        await provider.embed(["real"])


_REAL_ONNX_DEPENDENCIES = ("onnxruntime", "onnx", "tokenizers")
_REAL_ONNX_AVAILABLE = all(
    importlib.util.find_spec(name) is not None for name in _REAL_ONNX_DEPENDENCIES
)

_REAL_VOCAB = {
    "[PAD]": 0,
    "[UNK]": 1,
    "hello": 2,
    "world": 3,
    "привет": 4,
    "мир": 5,
}
_REAL_TABLE = [
    [0.0, 0.0, 0.0, 0.0],
    [1.0, 0.0, 0.0, 0.0],
    [2.0, 0.0, 0.0, 0.0],
    [0.0, 3.0, 0.0, 0.0],
    [0.0, 0.0, 4.0, 0.0],
    [0.0, 0.0, 0.0, 5.0],
]


def _normalize_expected(vector: list[float]) -> tuple[float, ...]:
    norm = math.sqrt(sum(value * value for value in vector))
    return tuple(value / norm for value in vector)


def _build_real_onnx_fixture(
    tmp_path: Path,
) -> tuple[Path, Path, dict[str, int], int]:
    onnx_module: Any = importlib.import_module("onnx")
    helper_module: Any = importlib.import_module("onnx.helper")
    tensor_proto: Any = onnx_module.TensorProto
    tokenizers_module: Any = importlib.import_module("tokenizers")
    models_module: Any = importlib.import_module("tokenizers.models")
    pretokenizers_module: Any = importlib.import_module("tokenizers.pre_tokenizers")

    tokenizer = tokenizers_module.Tokenizer(
        models_module.WordLevel(vocab=_REAL_VOCAB, unk_token="[UNK]")
    )
    tokenizer.pre_tokenizer = pretokenizers_module.Whitespace()
    tokenizer_path = tmp_path / "tokenizer.json"
    tokenizer.save(str(tokenizer_path))

    hidden = len(_REAL_TABLE[0])
    flat_table = [value for row in _REAL_TABLE for value in row]
    table_initializer = helper_module.make_tensor(
        "table",
        tensor_proto.FLOAT,
        [len(_REAL_TABLE), hidden],
        flat_table,
    )
    zero_initializer = helper_module.make_tensor(
        "zero",
        tensor_proto.FLOAT,
        [1],
        [0.0],
    )
    axes_initializer = helper_module.make_tensor(
        "axes",
        tensor_proto.INT64,
        [1],
        [2],
    )
    tokens_input = helper_module.make_tensor_value_info(
        "input_ids",
        tensor_proto.INT64,
        ["batch", "seq"],
    )
    mask_input = helper_module.make_tensor_value_info(
        "attention_mask",
        tensor_proto.INT64,
        ["batch", "seq"],
    )
    hidden_output = helper_module.make_tensor_value_info(
        "last_hidden_state",
        tensor_proto.FLOAT,
        ["batch", "seq", hidden],
    )
    nodes = [
        helper_module.make_node(
            "Gather",
            ["table", "input_ids"],
            ["token_embeddings"],
            axis=0,
        ),
        helper_module.make_node(
            "Cast",
            ["attention_mask"],
            ["mask_float"],
            to=tensor_proto.FLOAT,
        ),
        helper_module.make_node(
            "Unsqueeze",
            ["mask_float", "axes"],
            ["mask_3d"],
        ),
        helper_module.make_node(
            "Mul",
            ["mask_3d", "zero"],
            ["mask_zero"],
        ),
        helper_module.make_node(
            "Add",
            ["token_embeddings", "mask_zero"],
            ["last_hidden_state"],
        ),
    ]
    graph = helper_module.make_graph(
        nodes,
        "tiny-embed",
        [tokens_input, mask_input],
        [hidden_output],
        [table_initializer, zero_initializer, axes_initializer],
    )
    model = helper_module.make_model(
        graph,
        opset_imports=[helper_module.make_opsetid("", 13)],
        producer_name="hellen-test",
    )
    model.ir_version = 9
    onnx_module.checker.check_model(model)
    model_path = tmp_path / "tiny.onnx"
    onnx_module.save(model, str(model_path))
    return model_path, tokenizer_path, dict(_REAL_VOCAB), hidden


@pytest.mark.skipif(
    not _REAL_ONNX_AVAILABLE,
    reason="onnxruntime/onnx/tokenizers optional dependencies unavailable",
)
async def test_onnx_real_runtime_generated_model_tokenizer_embed_smoke(
    tmp_path: Path,
) -> None:
    model_path, tokenizer_path, _vocab, hidden = _build_real_onnx_fixture(tmp_path)
    assert tokenizer_path.is_file()
    assert model_path.is_file()

    # Default session_loader/tokenizer_loader (no fakes); tokenizer_path is
    # resolved by default from sibling tokenizer.json next to the model.
    config = OnnxEmbeddingConfig(
        model_path=str(model_path),
        model_id="tiny-real",
        model_key="onnx@tiny-real",
        dimension=hidden,
        normalized=True,
        max_tokens=16,
        batch=2,
    )
    provider = OnnxEmbeddingProvider(config)
    result = await provider.embed(["hello world", "привет мир", "hello unknown", "hello"])
    assert result.dimension == hidden
    assert result.count == 4
    assert result.normalized is True
    assert result.provider_id == "onnx"
    assert result.model_key == "onnx@tiny-real"
    assert result.model_spec == provider.spec
    assert all(len(vector) == hidden for vector in result.vectors)
    assert all(
        math.isclose(_norm(vector), 1.0, rel_tol=1e-5, abs_tol=1e-5) for vector in result.vectors
    )
    assert result.vectors[0] == pytest.approx(
        _normalize_expected([1.0, 1.5, 0.0, 0.0]),
        abs=1e-5,
    )
    assert result.vectors[1] == pytest.approx(
        _normalize_expected([0.0, 0.0, 2.0, 2.5]),
        abs=1e-5,
    )
    assert result.vectors[2] == pytest.approx((1.0, 0.0, 0.0, 0.0), abs=1e-5)
    # "hello" is the last item in batch 2 and is padded with pad id 0/mask 0;
    # mean pooling must ignore the padded position.
    assert result.vectors[3] == pytest.approx((1.0, 0.0, 0.0, 0.0), abs=1e-5)

    single = await provider.embed("hello")
    assert single.count == 1
    assert single.vectors[0] == pytest.approx((1.0, 0.0, 0.0, 0.0), abs=1e-5)
    unicode_result = await provider.embed(["привет мир"])
    assert unicode_result.vectors[0] == pytest.approx(
        _normalize_expected([0.0, 0.0, 2.0, 2.5]),
        abs=1e-5,
    )

    # Raw unnormalized output + lazy dimension inference via real run.
    raw_config = OnnxEmbeddingConfig(
        model_path=str(model_path),
        model_id="tiny-raw",
        model_key="onnx@tiny-raw",
        dimension=None,
        normalized=False,
        max_tokens=16,
        batch=1,
    )
    raw_provider = OnnxEmbeddingProvider(raw_config)
    assert raw_provider.dimension is None
    raw_result = await raw_provider.embed(["hello world", "привет мир"])
    assert raw_result.dimension == hidden
    assert raw_provider.spec.dimension == hidden
    assert raw_result.normalized is False
    assert raw_result.vectors[0] == pytest.approx((1.0, 1.5, 0.0, 0.0), abs=1e-5)
    assert raw_result.vectors[1] == pytest.approx((0.0, 0.0, 2.0, 2.5), abs=1e-5)

    # Dimension mismatch fails closed from real session output.
    mismatch_provider = OnnxEmbeddingProvider(
        OnnxEmbeddingConfig(
            model_path=str(model_path),
            model_id="tiny-mismatch",
            model_key="onnx@tiny-mismatch",
            dimension=3,
            normalized=True,
        )
    )
    with pytest.raises(OnnxEmbeddingDimensionError, match="dimension mismatch"):
        await mismatch_provider.embed(["hello world"])

    # Missing explicit tokenizer path fails closed in default tokenizer loader.
    missing_tokenizer_provider = OnnxEmbeddingProvider(
        OnnxEmbeddingConfig(
            model_path=str(model_path),
            model_id="tiny-no-tokenizer",
            model_key="onnx@tiny-no-tokenizer",
            dimension=hidden,
            tokenizer_path=str(tmp_path / "missing-tokenizer.json"),
        )
    )
    with pytest.raises(OnnxEmbeddingUnavailableError, match="tokenizer file not found"):
        await missing_tokenizer_provider.embed(["hello"])

    # Corrupt model file fails closed in default session loader.
    corrupt_model = tmp_path / "corrupt.onnx"
    corrupt_model.write_bytes(b"this is not an onnx model")
    corrupt_model_provider = OnnxEmbeddingProvider(
        OnnxEmbeddingConfig(
            model_path=str(corrupt_model),
            model_id="tiny-corrupt",
            model_key="onnx@tiny-corrupt",
            dimension=hidden,
        )
    )
    with pytest.raises(OnnxEmbeddingUnavailableError, match="failed to load ONNX model"):
        await corrupt_model_provider.embed(["hello"])

    # Corrupt tokenizer file fails closed in default tokenizer loader.
    corrupt_tokenizer = tmp_path / "corrupt-tokenizer.json"
    corrupt_tokenizer.write_text("{not valid tokenizer json", encoding="utf-8")
    corrupt_tokenizer_provider = OnnxEmbeddingProvider(
        OnnxEmbeddingConfig(
            model_path=str(model_path),
            model_id="tiny-corrupt-tok",
            model_key="onnx@tiny-corrupt-tok",
            dimension=hidden,
            tokenizer_path=str(corrupt_tokenizer),
        )
    )
    with pytest.raises(OnnxEmbeddingUnavailableError, match="failed to load ONNX tokenizer"):
        await corrupt_tokenizer_provider.embed(["hello"])
