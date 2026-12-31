"""tau/beta: OpenAI-compatible HTTP embedding provider adapter."""

from __future__ import annotations

import json
import threading
import time
from collections.abc import Callable
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from typing import Any

import pytest

from hellen_harness.beta.public.embedding_provider import (
    EmbeddingDimensionError,
    EmbeddingHTTPError,
    EmbeddingModelMismatchError,
    EmbeddingProviderRegistry,
    EmbeddingRequest,
    EmbeddingResponseError,
    EmbeddingResult,
    EmbeddingTimeoutError,
    EmbeddingTransportError,
    HttpEmbeddingConfig,
    HttpEmbeddingProvider,
    IEmbeddingProvider,
    resolve_embedding_provider,
)

Responder = Callable[[dict[str, Any], dict[str, str]], tuple[int, dict[str, str], bytes]]


class _Server:
    def __init__(self, responder: Responder) -> None:
        self.requests: list[dict[str, Any]] = []
        requests = self.requests

        class Handler(BaseHTTPRequestHandler):
            def do_POST(self) -> None:  # noqa: N802
                length = int(self.headers.get("Content-Length", "0"))
                raw = self.rfile.read(length)
                try:
                    payload = json.loads(raw.decode("utf-8"))
                except Exception:  # noqa: BLE001
                    payload = None
                headers = {key.lower(): value for key, value in self.headers.items()}
                request_info = {
                    "path": self.path,
                    "headers": headers,
                    "body": payload,
                    "raw": raw,
                }
                requests.append(request_info)
                status, response_headers, body = responder(request_info, headers)
                self.send_response(status)
                for key, value in response_headers.items():
                    self.send_header(key, value)
                self.send_header("Content-Length", str(len(body)))
                self.end_headers()
                self.wfile.write(body)

            def log_message(self, format: str, *args: Any) -> None:  # noqa: A002
                del format, args

        self.server = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
        self.server.daemon_threads = True
        self.thread = threading.Thread(target=self.server.serve_forever, daemon=True)
        self.thread.start()

    @property
    def url(self) -> str:
        host, port = self.server.server_address[:2]
        if isinstance(host, bytes):
            host = host.decode("utf-8")
        return f"http://{host}:{port}/v1/embeddings"

    def close(self) -> None:
        self.server.shutdown()
        self.server.server_close()
        self.thread.join(timeout=2.0)

    def __enter__(self) -> _Server:
        return self

    def __exit__(self, exc_type: Any, exc: Any, tb: Any) -> None:
        self.close()


def _json_response(
    payload: Any,
    *,
    status: int = 200,
) -> tuple[int, dict[str, str], bytes]:
    return (
        status,
        {"Content-Type": "application/json"},
        json.dumps(payload, ensure_ascii=False).encode("utf-8"),
    )


def _config(url: str, **overrides: Any) -> HttpEmbeddingConfig:
    values: dict[str, Any] = {
        "url": url,
        "model": "embed-model",
        "model_key": "acme.http@1",
        "provider_id": "acme.http",
        "dimension": 2,
        "dtype": "float32",
        "normalized": True,
        "timeout": 2.0,
        "batch": 8,
    }
    values.update(overrides)
    return HttpEmbeddingConfig(**values)


def test_http_config_defaults_validation_and_redacted_repr() -> None:
    config = HttpEmbeddingConfig(
        url="http://127.0.0.1:8080/v1/embeddings",
        model="text-embedding-3-small",
        dimension=2,
    )
    assert config.provider_id == "http"
    assert config.model_key == "http@text-embedding-3-small"
    assert config.dtype == "float32"
    assert config.normalized is True
    assert config.timeout > 0
    assert config.batch > 0
    assert config.spec.model_key == config.model_key
    assert config.spec.model_id == config.model
    assert config.headers == {}

    secret_config = _config(
        "http://127.0.0.1:8080/v1/embeddings",
        api_key="top-secret-key",
        headers={
            "X-Tenant": "acme",
            "X-Api-Key": "header-secret",
            "Authorization": "Bearer header-bearer",
        },
    )
    for rendered in (
        repr(secret_config),
        str(secret_config),
        repr(HttpEmbeddingProvider(secret_config)),
        str(HttpEmbeddingProvider(secret_config)),
    ):
        assert "top-secret-key" not in rendered
        assert "header-secret" not in rendered
        assert "header-bearer" not in rendered
        assert "***" in rendered
        assert "acme" in rendered or "X-Tenant" in rendered
    redacted = secret_config.to_dict()
    assert redacted["api_key"] == "***"
    assert redacted["headers"]["X-Api-Key"] == "***"
    assert redacted["headers"]["Authorization"] == "***"
    assert redacted["headers"]["X-Tenant"] == "acme"
    assert "top-secret-key" not in json.dumps(redacted)

    for overrides in (
        {"url": ""},
        {"url": "ftp://127.0.0.1/x"},
        {"url": "http:///missing-host"},
        {"url": "http://user:pass@127.0.0.1/x"},
        {"url": "http://127.0.0.1:99999/x"},
        {"url": "http://127.0.0.1/x\n"},
        {"model": ""},
        {"model": "bad model"},
        {"model_key": ""},
        {"model_key": "bad key"},
        {"provider_id": "bad id"},
        {"dimension": 0},
        {"dimension": True},
        {"dtype": "bogus"},
        {"normalized": "yes"},
        {"timeout": 0},
        {"timeout": True},
        {"timeout": float("inf")},
        {"batch": 0},
        {"batch": True},
        {"api_key": ""},
        {"api_key": "bad key"},
        {"api_key": "bad\nkey"},
        {"headers": {"Bad Header": "x"}},
        {"headers": {"X-Ok": "line\nbreak"}},
        {"headers": {"X-Ok": 123}},
    ):
        values = {
            "url": "http://127.0.0.1:8080/v1/embeddings",
            "model": "embed-model",
            "model_key": "acme.http@1",
            "provider_id": "acme.http",
            "dimension": 2,
            "dtype": "float32",
            "normalized": True,
            "timeout": 2.0,
            "batch": 8,
        }
        values.update(overrides)
        with pytest.raises(ValueError):
            HttpEmbeddingConfig(**values)  # type: ignore[arg-type]

    assert HttpEmbeddingProvider(config).spec == config.spec
    with pytest.raises(ValueError):
        HttpEmbeddingProvider()
    with pytest.raises(ValueError):
        HttpEmbeddingProvider(
            config,
            timeout=1.0,
        )

    kwargs_provider = HttpEmbeddingProvider(
        url="http://127.0.0.1:8080/v1/embeddings",
        model="m",
        model_key="acme.http@2",
        dimension=2,
        normalized=False,
    )
    assert kwargs_provider.spec.model_key == "acme.http@2"
    assert kwargs_provider.spec.normalized is False


async def test_http_embedding_success_auth_headers_unicode_and_registry() -> None:
    def responder(
        request: dict[str, Any],
        headers: dict[str, str],
    ) -> tuple[int, dict[str, str], bytes]:
        del headers
        inputs = request["body"]["input"]
        assert request["body"]["model"] == "embed-model"
        assert request["path"] == "/v1/embeddings"
        return _json_response(
            {
                "object": "list",
                "data": [
                    {"object": "embedding", "index": index, "embedding": [1.0, 0.0]}
                    for index, _text in enumerate(inputs)
                ],
            }
        )

    with _Server(responder) as server:
        config = _config(
            server.url,
            api_key="secret-api-key",
            headers={"X-Tenant": "tenant-1"},
        )
        provider = HttpEmbeddingProvider(config)
        assert isinstance(provider, IEmbeddingProvider)
        assert provider.config is config
        assert provider.spec == config.spec
        assert provider.model_spec == config.spec

        result = await provider.embed(["hello", "привет"])
        assert isinstance(result, EmbeddingResult)
        assert result.model_key == "acme.http@1"
        assert result.provider_id == "acme.http"
        assert result.dimension == 2
        assert result.vectors == ((1.0, 0.0), (1.0, 0.0))
        assert result.normalized is True
        assert result.model_spec == provider.spec

        assert len(server.requests) == 1
        request = server.requests[0]
        assert request["body"] == {"model": "embed-model", "input": ["hello", "привет"]}
        assert request["headers"]["authorization"] == "Bearer secret-api-key"
        assert request["headers"]["x-tenant"] == "tenant-1"
        assert request["headers"]["content-type"] == "application/json"
        # UTF-8 JSON body preserves unicode without ASCII-escaping.
        assert "привет".encode() in request["raw"]

        registry = EmbeddingProviderRegistry()
        registry.register(provider)
        assert registry.resolve("acme.http@1") is provider
        resolved = resolve_embedding_provider("acme.http@1", registry=registry)
        assert isinstance(resolved, HttpEmbeddingProvider)

        matching = await provider.embed(["x"], model_key="acme.http@1")
        assert matching.count == 1
        alias = await provider.embed(["x"], model="embed-model")
        assert alias.count == 1
        with pytest.raises(EmbeddingModelMismatchError):
            await provider.embed(["x"], model_key="other@1")
        with pytest.raises(EmbeddingModelMismatchError):
            await provider.embed(EmbeddingRequest(texts=("x",), model_key="other@1"))
        with pytest.raises(EmbeddingModelMismatchError):
            await provider.embed(EmbeddingRequest(texts=("x",), modality="image"))

        before_empty = len(server.requests)
        empty = await provider.embed([])
        assert empty.vectors == ()
        assert len(server.requests) == before_empty  # empty batch makes no HTTP call
        assert (
            await provider.embed_request(EmbeddingRequest(texts=("a",), model_key="acme.http@1"))
            == matching
        )
        before_bad = len(server.requests)
        with pytest.raises(ValueError):
            await provider.embed(["bad\ud800"])
        assert len(server.requests) == before_bad


async def test_http_embedding_batch_split_and_embeddings_response_variant() -> None:
    def responder(
        request: dict[str, Any],
        headers: dict[str, str],
    ) -> tuple[int, dict[str, str], bytes]:
        del headers
        inputs = request["body"]["input"]
        vectors = [[1.0, 0.0] if text != "c" else [0.0, 1.0] for text in inputs]
        return _json_response({"embeddings": vectors})

    with _Server(responder) as server:
        provider = HttpEmbeddingProvider(_config(server.url, batch=2))
        result = await provider.embed(["a", "b", "c", "d", "e"])
        assert result.count == 5
        assert result.vectors == (
            (1.0, 0.0),
            (1.0, 0.0),
            (0.0, 1.0),
            (1.0, 0.0),
            (1.0, 0.0),
        )
        assert [len(request["body"]["input"]) for request in server.requests] == [2, 2, 1]
        assert [request["body"]["input"] for request in server.requests] == [
            ["a", "b"],
            ["c", "d"],
            ["e"],
        ]

        # Dict items inside embeddings[] are accepted too.
        def responder2(request: dict[str, Any], headers: dict[str, str]) -> Any:
            del headers
            count = len(request["body"]["input"])
            return _json_response(
                {
                    "embeddings": [
                        {"index": index, "embedding": [1.0, 0.0]} for index in range(count)
                    ]
                }
            )

    with _Server(responder2) as server2:
        provider2 = HttpEmbeddingProvider(_config(server2.url))
        result2 = await provider2.embed(["x"])
        assert result2.vectors == ((1.0, 0.0),)


async def test_http_embedding_error_status_and_secret_redaction() -> None:
    def responder(
        request: dict[str, Any],
        headers: dict[str, str],
    ) -> tuple[int, dict[str, str], bytes]:
        del request, headers
        return (
            401,
            {"Content-Type": "application/json"},
            json.dumps(
                {
                    "error": "invalid api key top-secret-key",
                    "echo": "Bearer top-secret-key",
                    "header": "Bearer header-bearer",
                }
            ).encode("utf-8"),
        )

    with _Server(responder) as server:
        config = _config(
            server.url,
            api_key="top-secret-key",
            headers={
                "Authorization": "Bearer header-bearer",
                "X-Api-Key": "header-secret",
                "X-Tenant": "acme",
            },
        )
        provider = HttpEmbeddingProvider(config)
        with pytest.raises(EmbeddingHTTPError) as exc_info:
            await provider.embed(["x"])
        error = exc_info.value
        assert error.status_code == 401
        assert "401" in str(error)
        for secret in (
            "top-secret-key",
            "header-bearer",
            "header-secret",
        ):
            assert secret not in str(error)
            assert secret not in repr(error)
        assert "top-secret-key" not in repr(config)
        assert "top-secret-key" not in repr(provider)


async def test_http_embedding_timeout_fail_closed() -> None:
    def slow_responder(
        request: dict[str, Any],
        headers: dict[str, str],
    ) -> tuple[int, dict[str, str], bytes]:
        del request, headers
        time.sleep(0.8)
        return _json_response({"data": [{"embedding": [1.0, 0.0]}]})

    with _Server(slow_responder) as server:
        provider = HttpEmbeddingProvider(
            _config(server.url, timeout=0.15, api_key="timeout-secret")
        )
        started = time.monotonic()
        with pytest.raises((EmbeddingTimeoutError, TimeoutError)) as exc_info:
            await provider.embed(["x"])
        elapsed = time.monotonic() - started
        assert elapsed < 0.8
        assert "timed out" in str(exc_info.value).lower()
        assert "timeout-secret" not in str(exc_info.value)


async def test_http_embedding_malformed_and_dimension_mismatch_fail_closed() -> None:
    responses: list[tuple[int, dict[str, str], bytes]] = [
        (200, {"Content-Type": "application/json"}, b"not-json-secret-token"),
        (
            200,
            {"Content-Type": "application/json"},
            json.dumps({"data": [{"embedding": [1.0, 0.0, 0.0]}]}).encode(),
        ),
        (
            200,
            {"Content-Type": "application/json"},
            json.dumps({"data": [{"embedding": [1.0, 0.0]}]}).encode(),
        ),
        (
            200,
            {"Content-Type": "application/json"},
            json.dumps({"unexpected": []}).encode(),
        ),
        (
            200,
            {"Content-Type": "application/json"},
            json.dumps({"data": [{"embedding": [1.0, 1.0]}]}).encode(),
        ),
        (
            500,
            {"Content-Type": "text/plain"},
            b"server failed secret-token",
        ),
    ]

    def responder(
        request: dict[str, Any],
        headers: dict[str, str],
    ) -> tuple[int, dict[str, str], bytes]:
        del request, headers
        return responses.pop(0)

    with _Server(responder) as server:
        provider = HttpEmbeddingProvider(_config(server.url, api_key="secret-token"))
        with pytest.raises(EmbeddingResponseError) as malformed:
            await provider.embed(["x"])
        assert "JSON" in str(malformed.value)
        assert "secret-token" not in str(malformed.value)
        with pytest.raises(EmbeddingDimensionError) as dimension:
            await provider.embed(["x"])
        assert "dimension mismatch" in str(dimension.value).lower()
        assert "expected 2" in str(dimension.value)
        with pytest.raises(EmbeddingResponseError) as count:
            await provider.embed(["a", "b"])
        assert "count mismatch" in str(count.value)
        with pytest.raises(EmbeddingResponseError):
            await provider.embed(["x"])
        # normalized=True rejects non-unit response vector via EmbeddingResult validation.
        with pytest.raises(ValueError):
            await provider.embed(["x"])
        with pytest.raises(EmbeddingHTTPError) as status:
            await provider.embed(["x"])
        assert status.value.status_code == 500
        assert "500" in str(status.value)
        assert "secret-token" not in str(status.value)

    # normalized=False accepts the same unnormalized vector.
    with _Server(
        lambda request, headers: _json_response({"data": [{"embedding": [1.0, 1.0]}]})
    ) as server2:
        provider2 = HttpEmbeddingProvider(_config(server2.url, normalized=False))
        result = await provider2.embed(["x"])
        assert result.vectors == ((1.0, 1.0),)
        assert result.normalized is False


async def test_http_embedding_transport_error_fail_closed() -> None:
    # Closed local port: connection refused; no secret leaks in error.
    server = ThreadingHTTPServer(("127.0.0.1", 0), BaseHTTPRequestHandler)
    host, port = server.server_address[:2]
    if isinstance(host, bytes):
        host = host.decode("utf-8")
    server.server_close()
    provider = HttpEmbeddingProvider(
        _config(
            f"http://{host}:{port}/v1/embeddings",
            timeout=0.5,
            api_key="transport-secret",
        )
    )
    with pytest.raises((EmbeddingTransportError, EmbeddingHTTPError)) as exc_info:
        await provider.embed(["x"])
    assert "transport-secret" not in str(exc_info.value)
