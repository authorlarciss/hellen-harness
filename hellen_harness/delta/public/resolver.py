"""Фабрики адаптеров рантайма."""

from __future__ import annotations

from pathlib import Path
from typing import TYPE_CHECKING

from hellen_storage.psi.contracts.alpha import IBlobStore

from hellen_harness.delta.public.interfaces import IResponder
from hellen_harness.psi.contracts.alpha import ImageBackend, IModelProvider

if TYPE_CHECKING:
    from hellen_harness.delta._internal.forge_image import ForgeImageBackend
    from hellen_harness.delta._internal.http_model import HttpModelProvider


class AgentResolver:
    """Собрать адаптеры, не раскрывая `_internal` наружу."""

    def make_echo_responder(self) -> IResponder:
        from hellen_harness.delta._internal.responder import EchoResponder

        return EchoResponder()

    def make_command_responder(
        self,
        command: tuple[str, ...],
        *,
        timeout: float = 60.0,
        cwd: Path | None = None,
    ) -> IResponder:
        from hellen_harness.delta._internal.command import CommandResponder

        return CommandResponder(command=command, timeout=timeout, cwd=cwd)

    def make_http_responder(
        self,
        url: str,
        model: str,
        *,
        api_key: str | None = None,
        timeout: float = 60.0,
        blob_store: IBlobStore | None = None,
    ) -> IResponder:
        from hellen_harness.delta._internal.http import HttpResponder

        return HttpResponder(
            url=url,
            model=model,
            api_key=api_key,
            timeout=timeout,
            blob_store=blob_store,
        )

    def make_http_model_provider(
        self,
        url: str,
        model: str,
        *,
        api_key: str | None = None,
        timeout: float = 60.0,
        provider_id: str = "http",
        capabilities: tuple[str, ...] = ("chat", "stream", "usage"),
        context_window: int = 8192,
        max_output: int = 1024,
        tokenizer: str | None = "heuristic",
        usage: bool = True,
        tools: bool = True,
        blob_store: IBlobStore | None = None,
        vision: bool = False,
    ) -> IModelProvider:
        from hellen_harness.delta._internal.http_model import HttpModelProvider

        return HttpModelProvider(
            url=url,
            model=model,
            api_key=api_key,
            timeout=timeout,
            provider_id=provider_id,
            capabilities=capabilities,
            context_window=context_window,
            max_output=max_output,
            tokenizer=tokenizer,
            usage=usage,
            tools=tools,
            blob_store=blob_store,
            vision=vision,
        )

    def make_forge_image_backend(
        self,
        base_url: str,
        timeout: float = 60.0,
        *,
        api_key: str | None = None,
        secret: str | None = None,
    ) -> ImageBackend:
        from hellen_harness.delta._internal.forge_image import ForgeImageBackend

        return ForgeImageBackend(
            base_url=base_url,
            timeout=timeout,
            api_key=api_key,
            secret=secret,
        )

    def resolve_forge_image_backend(
        self,
        base_url: str,
        timeout: float = 60.0,
        *,
        api_key: str | None = None,
        secret: str | None = None,
    ) -> ImageBackend:
        return self.make_forge_image_backend(
            base_url,
            timeout=timeout,
            api_key=api_key,
            secret=secret,
        )

    def resolve_http_model_provider(
        self,
        url: str,
        model: str,
        *,
        api_key: str | None = None,
        timeout: float = 60.0,
        blob_store: IBlobStore | None = None,
        vision: bool = False,
        **kwargs: object,
    ) -> IModelProvider:
        return self.make_http_model_provider(
            url,
            model,
            api_key=api_key,
            timeout=timeout,
            blob_store=blob_store,
            vision=vision,
            **kwargs,  # type: ignore[arg-type]
        )


def __getattr__(name: str) -> object:
    if name == "HttpModelProvider":
        from hellen_harness.delta._internal.http_model import HttpModelProvider

        return HttpModelProvider
    if name == "ForgeImageBackend":
        from hellen_harness.delta._internal.forge_image import ForgeImageBackend

        return ForgeImageBackend
    raise AttributeError(name)


__all__ = ["AgentResolver", "ForgeImageBackend", "HttpModelProvider"]
