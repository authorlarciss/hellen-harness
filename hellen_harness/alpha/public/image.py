"""Контракт image edit backend для local VLM/SDXL сценария."""

from __future__ import annotations

from collections.abc import Mapping
from typing import Any, Protocol, runtime_checkable

from hellen_harness.alpha.public.errors import ResponderError


class ImageBackendError(ResponderError):
    """ImageBackend не смог получить/разобрать результат."""


@runtime_checkable
class ImageBackend(Protocol):
    """Минимальный backend редактирования изображения.

    Возвращает `(out_bytes, media_type)`; bytes остаются вне manifest и
    передаются только через blob storage.
    """

    async def edit(
        self,
        init_bytes: bytes,
        media_type: str,
        prompt: str,
        params: Mapping[str, Any],
    ) -> tuple[bytes, str]: ...


__all__ = ["ImageBackend", "ImageBackendError"]
