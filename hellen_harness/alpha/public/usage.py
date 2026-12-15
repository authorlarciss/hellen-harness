"""Токены ответа: prompt/completion/total."""

from __future__ import annotations

from dataclasses import dataclass


@dataclass(frozen=True, slots=True)
class TokenUsage:
    """Usage от провайдера; все значения — неотрицательные."""

    prompt_tokens: int
    completion_tokens: int
    total_tokens: int

    def __post_init__(self) -> None:
        for name, value in (
            ("prompt_tokens", self.prompt_tokens),
            ("completion_tokens", self.completion_tokens),
            ("total_tokens", self.total_tokens),
        ):
            if isinstance(value, bool) or not isinstance(value, int) or value < 0:
                raise ValueError(f"usage.{name} must be a non-negative integer")
        if self.total_tokens < self.prompt_tokens + self.completion_tokens:
            raise ValueError("usage.total_tokens must cover prompt+completion")


__all__ = ["TokenUsage"]
