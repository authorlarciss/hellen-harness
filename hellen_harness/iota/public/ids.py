"""Генерация идентификаторов harness."""

from __future__ import annotations

from uuid import uuid4

from hellen_harness.psi.contracts.alpha import (
    ClientId,
    CompactionId,
    DynId,
    EffectId,
    NoteId,
    PinId,
    SessionId,
    SummaryId,
    TurnId,
)


def _new(prefix: str) -> str:
    return f"{prefix}_{uuid4().hex}"


def new_session_id() -> SessionId:
    return SessionId(_new("s"))


def new_turn_id() -> TurnId:
    return TurnId(_new("t"))


def new_dyn_id() -> DynId:
    return DynId(_new("d"))


def new_pin_id() -> PinId:
    return PinId(_new("p"))


def new_note_id() -> NoteId:
    return NoteId(_new("n"))


def new_effect_id() -> EffectId:
    return EffectId(_new("e"))


def new_summary_id() -> SummaryId:
    return SummaryId(_new("sum"))


def new_compaction_id() -> CompactionId:
    return CompactionId(_new("cmp"))


def new_client_id() -> ClientId:
    return ClientId(_new("c"))


__all__ = [
    "new_client_id",
    "new_compaction_id",
    "new_dyn_id",
    "new_effect_id",
    "new_note_id",
    "new_pin_id",
    "new_session_id",
    "new_summary_id",
    "new_turn_id",
]
