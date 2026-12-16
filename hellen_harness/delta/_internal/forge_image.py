"""Forge/A1111-compatible ImageBackend adapter."""

from __future__ import annotations

import asyncio
import base64
import binascii
import json
import socket
from collections.abc import Mapping
from dataclasses import dataclass, field
from typing import Any
from urllib.error import HTTPError, URLError
from urllib.parse import urlsplit
from urllib.request import Request, urlopen

from hellen_harness.psi.contracts.alpha import ImageBackendError


@dataclass(frozen=True, slots=True, init=False)
class ForgeImageBackend:
    """POST `/sdapi/v1/img2img` в Forge/A1111 API.

    base_url/timeout — конфигурация; api_key/secret не попадают в repr.
    """

    base_url: str
    timeout: float
    api_key: str | None = field(repr=False)

    def __init__(
        self,
        base_url: str,
        timeout: float = 60.0,
        api_key: str | None = None,
        *,
        secret: str | None = None,
    ) -> None:
        if api_key is not None and secret is not None and api_key != secret:
            raise ValueError("pass api_key or secret, not both")
        key = api_key if api_key is not None else secret
        if key is not None and (not isinstance(key, str) or not key.strip()):
            raise ValueError("forge image backend api_key must be non-empty or None")
        if not isinstance(base_url, str) or not base_url.strip():
            raise ValueError("forge image backend base_url must be non-empty")
        parsed = urlsplit(base_url)
        if parsed.scheme not in {"http", "https"} or not parsed.netloc:
            raise ValueError(f"forge image backend base_url must be http(s), got {base_url!r}")
        if parsed.query or parsed.fragment:
            raise ValueError("forge image backend base_url must not contain query/fragment")
        if isinstance(timeout, bool) or not isinstance(timeout, (int, float)) or timeout <= 0:
            raise ValueError("forge image backend timeout must be positive")
        object.__setattr__(self, "base_url", base_url.rstrip("/"))
        object.__setattr__(self, "timeout", float(timeout))
        object.__setattr__(self, "api_key", key)

    @property
    def endpoint(self) -> str:
        base = self.base_url
        if base.endswith("/sdapi/v1/img2img"):
            return base
        if base.endswith("/sdapi/v1"):
            return base + "/img2img"
        return base + "/sdapi/v1/img2img"

    async def edit(
        self,
        init_bytes: bytes,
        media_type: str,
        prompt: str,
        params: Mapping[str, Any],
    ) -> tuple[bytes, str]:
        if not isinstance(init_bytes, (bytes, bytearray, memoryview)):
            raise ImageBackendError("forge image backend init_bytes must be bytes")
        if not isinstance(prompt, str) or not prompt.strip():
            raise ImageBackendError("forge image backend requires non-empty prompt")
        payload = self._payload(bytes(init_bytes), prompt, params)
        return await asyncio.to_thread(self._post, payload)

    def _payload(
        self,
        init_bytes: bytes,
        prompt: str,
        params: Mapping[str, Any],
    ) -> dict[str, Any]:
        denoise = params.get("denoise", params.get("denoising_strength", 0.75))
        if isinstance(denoise, bool) or not isinstance(denoise, (int, float)):
            raise ImageBackendError("forge denoise must be a number")
        if not 0.0 <= float(denoise) <= 1.0:
            raise ImageBackendError("forge denoise must be between 0 and 1")
        steps = params.get("steps", 20)
        if isinstance(steps, bool) or not isinstance(steps, int) or steps < 1:
            raise ImageBackendError("forge steps must be a positive integer")
        seed = params.get("seed", -1)
        if isinstance(seed, bool) or not isinstance(seed, int):
            raise ImageBackendError("forge seed must be an integer")
        return {
            "init_images": [base64.b64encode(init_bytes).decode("ascii")],
            "prompt": prompt,
            "denoising_strength": float(denoise),
            "steps": steps,
            "seed": seed,
        }

    def _headers(self) -> dict[str, str]:
        headers = {"Content-Type": "application/json"}
        if self.api_key is not None:
            headers["Authorization"] = f"Bearer {self.api_key}"
        return headers

    def _post(self, payload: dict[str, Any]) -> tuple[bytes, str]:
        request = Request(
            self.endpoint,
            data=json.dumps(payload, ensure_ascii=False).encode("utf-8"),
            headers=self._headers(),
            method="POST",
        )
        try:
            with urlopen(request, timeout=self.timeout) as response:  # noqa: S310
                raw = response.read()
        except HTTPError as error:
            detail = error.read().decode("utf-8", "replace")[:500]
            raise ImageBackendError(f"forge image backend {error.code}: {detail}") from error
        except URLError as error:
            if isinstance(error.reason, (TimeoutError, socket.timeout)):
                raise ImageBackendError(
                    f"forge image backend timeout after {self.timeout}s"
                ) from error
            raise ImageBackendError(f"forge image backend unavailable: {error.reason}") from error
        except TimeoutError as error:
            raise ImageBackendError(f"forge image backend timeout after {self.timeout}s") from error
        except OSError as error:
            raise ImageBackendError(f"forge image backend unavailable: {error}") from error
        try:
            data: Any = json.loads(raw)
        except json.JSONDecodeError as error:
            raise ImageBackendError("forge image backend returned invalid JSON") from error
        if not isinstance(data, dict):
            raise ImageBackendError("forge image backend returned non-object JSON")
        images = data.get("images")
        if not isinstance(images, list) or not images:
            raise ImageBackendError("forge image backend returned no images")
        first = images[0]
        if not isinstance(first, str) or not first.strip():
            raise ImageBackendError("forge image backend returned invalid image entry")
        if first.startswith("data:") and "," in first:
            first = first.split(",", 1)[1]
        try:
            image_bytes = base64.b64decode(first, validate=True)
        except (binascii.Error, ValueError) as error:
            raise ImageBackendError("forge image backend returned invalid base64 image") from error
        if not image_bytes:
            raise ImageBackendError("forge image backend returned empty image")
        return image_bytes, "image/png"


__all__ = ["ForgeImageBackend"]
