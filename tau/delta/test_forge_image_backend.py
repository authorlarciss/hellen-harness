"""tau/delta: Forge/A1111-compatible ImageBackend."""

from __future__ import annotations

import base64
import json
import threading
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from typing import Any

import pytest

from hellen_harness.delta.public import AgentResolver, ForgeImageBackend
from hellen_harness.psi.contracts.alpha import ImageBackend, ImageBackendError

INIT_BYTES = b"\x89PNG\r\n\x1a\ninit-image"
OUT_BYTES = b"\x89PNG\r\n\x1a\nout-image"
OUT_B64 = base64.b64encode(OUT_BYTES).decode("ascii")


class FakeForge(BaseHTTPRequestHandler):
    calls: list[dict[str, Any]] = []
    mode = "ok"

    def _json(self, payload: Any, status: int = 200) -> None:
        body = json.dumps(payload).encode()
        self.send_response(status)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def do_POST(self) -> None:  # noqa: N802
        length = int(self.headers.get("Content-Length", "0"))
        raw = self.rfile.read(length)
        body = json.loads(raw or b"{}")
        FakeForge.calls.append(
            {
                "path": self.path,
                "body": body,
                "auth": self.headers.get("Authorization"),
            }
        )
        if self.mode == "sleep":
            time.sleep(0.25)
        if self.mode == "http_error":
            self.send_response(500)
            self.end_headers()
            self.wfile.write(b"forge boom")
            return
        if self.mode == "bad_json":
            payload = b"not json"
            self.send_response(200)
            self.send_header("Content-Length", str(len(payload)))
            self.end_headers()
            self.wfile.write(payload)
            return
        if self.mode == "no_images":
            self._json({"info": "no image"})
            return
        if self.mode == "bad_base64":
            self._json({"images": ["!!!not-base64!!!"]})
            return
        self._json({"images": [OUT_B64], "info": "ok"})

    def log_message(self, format: str, *args: object) -> None:  # noqa: A002
        return


@pytest.fixture()
def base_url() -> Any:
    FakeForge.calls = []
    FakeForge.mode = "ok"
    server = ThreadingHTTPServer(("127.0.0.1", 0), FakeForge)
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    try:
        yield f"http://127.0.0.1:{server.server_address[1]}"
    finally:
        server.shutdown()
        server.server_close()
        thread.join(timeout=5)


async def test_forge_image_backend_request_payload_and_response(base_url: str) -> None:
    backend = AgentResolver().make_forge_image_backend(
        base_url,
        timeout=5,
        api_key="super-secret",
    )
    assert isinstance(backend, ImageBackend)
    image, media_type = await backend.edit(
        INIT_BYTES,
        "image/png",
        "make blue",
        {"denoise": 0.4, "steps": 12, "seed": 42},
    )
    assert image == OUT_BYTES
    assert media_type == "image/png"
    call = FakeForge.calls[-1]
    assert call["path"] == "/sdapi/v1/img2img"
    assert call["auth"] == "Bearer super-secret"
    body = call["body"]
    assert base64.b64decode(body["init_images"][0]) == INIT_BYTES
    assert body["prompt"] == "make blue"
    assert body["denoising_strength"] == 0.4
    assert body["steps"] == 12
    assert body["seed"] == 42


async def test_forge_image_backend_defaults_and_endpoint_variants(base_url: str) -> None:
    backend = ForgeImageBackend(base_url + "/", timeout=5)
    image, media_type = await backend.edit(INIT_BYTES, "image/png", "p", {})
    assert image == OUT_BYTES and media_type == "image/png"
    body = FakeForge.calls[-1]["body"]
    assert body["denoising_strength"] == 0.75
    assert body["steps"] == 20
    assert body["seed"] == -1
    assert ForgeImageBackend(base_url + "/sdapi/v1").endpoint.endswith("/sdapi/v1/img2img")
    assert ForgeImageBackend(base_url + "/sdapi/v1/img2img").endpoint.endswith("/sdapi/v1/img2img")


async def test_forge_image_backend_errors(base_url: str) -> None:
    backend = ForgeImageBackend(base_url, timeout=5)

    FakeForge.mode = "http_error"
    with pytest.raises(ImageBackendError, match="500"):
        await backend.edit(INIT_BYTES, "image/png", "p", {})

    FakeForge.mode = "bad_json"
    with pytest.raises(ImageBackendError, match="JSON"):
        await backend.edit(INIT_BYTES, "image/png", "p", {})

    FakeForge.mode = "no_images"
    with pytest.raises(ImageBackendError, match="no images"):
        await backend.edit(INIT_BYTES, "image/png", "p", {})

    FakeForge.mode = "bad_base64"
    with pytest.raises(ImageBackendError, match="base64"):
        await backend.edit(INIT_BYTES, "image/png", "p", {})


async def test_forge_image_backend_timeout(base_url: str) -> None:
    backend = ForgeImageBackend(base_url, timeout=0.05)
    FakeForge.mode = "sleep"
    with pytest.raises(ImageBackendError, match="timeout"):
        await backend.edit(INIT_BYTES, "image/png", "p", {})


def test_forge_image_backend_validation_and_secret_repr() -> None:
    backend = ForgeImageBackend("http://127.0.0.1:1", 5, secret="hidden-secret")
    assert "hidden-secret" not in repr(backend)
    assert "api_key" not in repr(backend)
    assert backend.api_key == "hidden-secret"
    with pytest.raises(ValueError):
        ForgeImageBackend("ftp://127.0.0.1", 5)
    with pytest.raises(ValueError):
        ForgeImageBackend("http://127.0.0.1?x=1", 5)
    with pytest.raises(ValueError):
        ForgeImageBackend("http://127.0.0.1", 0)
    with pytest.raises(ValueError):
        ForgeImageBackend("http://127.0.0.1", 5, api_key="a", secret="b")
    with pytest.raises(ValueError):
        ForgeImageBackend("http://127.0.0.1", 5, api_key="  ")

    resolved = AgentResolver().resolve_forge_image_backend(
        "http://127.0.0.1:1",
        timeout=7,
        api_key="k",
    )
    assert isinstance(resolved, ImageBackend)
