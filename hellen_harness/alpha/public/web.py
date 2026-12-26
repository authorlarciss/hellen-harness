"""Web contracts: search provider/source DTO."""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass
from typing import Protocol, runtime_checkable


@dataclass(frozen=True, slots=True)
class WebSearchItem:
    """Один результат web.search."""

    title: str
    url: str
    snippet: str = ""
    published_at: str | None = None

    def __post_init__(self) -> None:
        if not isinstance(self.title, str) or not self.title.strip():
            raise ValueError("web search item title must be non-empty")
        if not isinstance(self.url, str) or not self.url.strip():
            raise ValueError("web search item url must be non-empty")
        if not isinstance(self.snippet, str):
            raise ValueError("web search item snippet must be a string")
        if self.published_at is not None and not isinstance(self.published_at, str):
            raise ValueError("web search item published_at must be a string or None")


@runtime_checkable
class WebSearchProvider(Protocol):
    """Injectable provider для web.search (внешний backend опционален)."""

    async def search(self, query: str, limit: int) -> Sequence[WebSearchItem]: ...


__all__ = ["WebSearchItem", "WebSearchProvider"]
