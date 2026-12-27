"""Opt-in auto DynSummary generator protocol/DTO (ADR-0011)."""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass
from typing import Any, Protocol, runtime_checkable

from hellen_harness.alpha.public.model import (
    DynOwner,
    DynStatus,
    Session,
    TurnId,
)
from hellen_harness.alpha.public.usage import TokenUsage

AUTO_DYN_SUMMARY_STATUSES = frozenset({DynStatus.ACTIVE, DynStatus.PARTIAL})


@dataclass(frozen=True, slots=True)
class DynSummaryDraft:
    """Text/status/usage result returned by a DynSummaryGenerator."""

    text: str
    status: DynStatus = DynStatus.ACTIVE
    usage: TokenUsage | None = None
    source: str | None = None

    def __post_init__(self) -> None:
        if not isinstance(self.text, str) or not self.text.strip():
            raise ValueError("dyn summary draft text must be non-empty")
        if not isinstance(self.status, DynStatus):
            object.__setattr__(self, "status", DynStatus(self.status))
        if self.status not in AUTO_DYN_SUMMARY_STATUSES:
            raise ValueError("dyn summary draft status must be active or partial")
        if self.usage is not None and not isinstance(self.usage, TokenUsage):
            raise ValueError("dyn summary draft usage must be TokenUsage or None")
        if self.source is not None and (
            not isinstance(self.source, str) or not self.source.strip()
        ):
            raise ValueError("dyn summary draft source must be non-empty string or None")


GeneratedDynSummary = DynSummaryDraft
DynSummaryResult = DynSummaryDraft


@runtime_checkable
class DynSummaryGenerator(Protocol):
    """Sync/async callable or object with generate(session, turn_ids, owner?)."""

    def generate(
        self,
        session: Session,
        turn_ids: Sequence[TurnId],
        owner: DynOwner | None = None,
    ) -> Any: ...


__all__ = [
    "AUTO_DYN_SUMMARY_STATUSES",
    "DynSummaryDraft",
    "DynSummaryGenerator",
    "DynSummaryResult",
    "GeneratedDynSummary",
]
