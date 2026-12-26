"""Линия сессии и типизированное чтение LogRecord."""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from typing import Any

from hellen_storage.psi.contracts.alpha import BlobRef

from hellen_harness.psi.contracts.alpha import (
    DYN,
    EFFECT,
    PIN,
    TURN_KINDS,
    DynAuthor,
    DynId,
    DynOwner,
    DynStatus,
    DynTurn,
    Effect,
    EffectId,
    EffectKind,
    FinishReason,
    LogRecord,
    Pin,
    PinAuthor,
    PinId,
    SessionId,
    Turn,
    TurnAuthor,
    TurnId,
    TurnKind,
    TurnStatus,
)

FALLBACK_LIMIT = 400


def _text(payload: dict[str, Any], key: str) -> str:
    value = payload.get(key)
    if not isinstance(value, str) or not value.strip():
        raise ValueError(f"payload field {key!r} must be a non-empty string")
    return value


def turn_from(record: LogRecord, session_id: SessionId) -> Turn:
    payload = record.payload
    try:
        raw_text = payload.get("text")
        if not isinstance(raw_text, str):
            raise ValueError("payload field 'text' must be a string")
        status_raw = payload.get("status", TurnStatus.COMPLETE.value)
        status = status_raw if isinstance(status_raw, TurnStatus) else TurnStatus(str(status_raw))
        finish_raw = payload.get("finish_reason")
        finish_reason: FinishReason | None = None
        if finish_raw is not None:
            finish_reason = (
                finish_raw
                if isinstance(finish_raw, FinishReason)
                else FinishReason(str(finish_raw))
            )
        raw_error = payload.get("error_code")
        if raw_error is not None and (not isinstance(raw_error, str) or not raw_error.strip()):
            raise ValueError("payload field 'error_code' must be non-empty string")
        author_text = _text(payload, "author")
        author = TurnAuthor(author_text)
        kind_raw = payload.get("kind")
        kind: TurnKind | None = None
        if kind_raw is not None:
            kind = kind_raw if isinstance(kind_raw, TurnKind) else TurnKind(str(kind_raw))
        owner_raw = payload.get("owner", "shared")
        owner = (
            owner_raw
            if isinstance(owner_raw, DynOwner)
            else DynOwner("shared" if owner_raw is None else str(owner_raw))
        )
        raw_sender = payload.get("sender_participant_id")
        raw_target = payload.get("target_participant_id")
        raw_exchange = payload.get("exchange_id")
        return Turn(
            id=TurnId(_text(payload, "turn_id")),
            session_id=session_id,
            author=author,
            text=raw_text,
            parent_id=(
                None if payload.get("parent_id") is None else TurnId(str(payload["parent_id"]))
            ),
            branch=int(payload.get("branch", 0)),
            frame_id=None if payload.get("frame_id") is None else str(payload["frame_id"]),
            created_at=record.at,
            attachments=_attachments_from_payload(payload.get("attachments")),
            status=status,
            finish_reason=finish_reason,
            error_code=raw_error,
            kind=kind,
            owner=owner,
            sender_participant_id=(None if raw_sender is None else str(raw_sender)),
            target_participant_id=(None if raw_target is None else str(raw_target)),
            exchange_id=(None if raw_exchange is None else str(raw_exchange)),
        )
    except (TypeError, ValueError) as error:
        from hellen_harness.psi.contracts.alpha import RecordDecodeError

        raise RecordDecodeError(f"bad turn payload: {error}") from error


def _attachments_from_payload(raw: object) -> tuple[BlobRef, ...]:
    if raw is None:
        return ()
    if not isinstance(raw, Sequence) or isinstance(raw, str | bytes):
        raise ValueError("attachments must be a list")
    refs: list[BlobRef] = []
    for item in raw:
        if isinstance(item, BlobRef):
            refs.append(item)
            continue
        if not isinstance(item, Mapping):
            raise ValueError("attachment must be an object")
        refs.append(
            BlobRef(
                sha256=str(item["sha256"]),
                media_type=str(item["media_type"]),
                size=int(item["size"]),
            )
        )
    return tuple(refs)


def dyn_from(record: LogRecord, session_id: SessionId) -> DynTurn:
    payload = record.payload
    try:
        raw = payload.get("covers")
        if not isinstance(raw, list | tuple) or len(raw) != 2:
            raise ValueError("dyn covers must be a pair")
        static_turn_id = TurnId(_text(payload, "static_turn_id"))
        start_raw = payload.get("start_turn_id", payload.get("start_turn"))
        end_raw = payload.get("end_turn_id", payload.get("end_turn"))
        status_raw = payload.get("status", DynStatus.ACTIVE.value)
        return DynTurn(
            id=DynId(_text(payload, "dyn_id")),
            session_id=session_id,
            static_turn_id=static_turn_id,
            covers_from=int(raw[0]),
            covers_to=int(raw[1]),
            text=_text(payload, "text"),
            author=DynAuthor(_text(payload, "author")),
            created_at=record.at,
            supersedes=(
                None if payload.get("supersedes") is None else DynId(str(payload["supersedes"]))
            ),
            dyn_parent=(
                None if payload.get("dyn_parent") is None else DynId(str(payload["dyn_parent"]))
            ),
            start_turn_id=(static_turn_id if start_raw is None else TurnId(str(start_raw))),
            end_turn_id=(static_turn_id if end_raw is None else TurnId(str(end_raw))),
            status=DynStatus(str(status_raw)),
            owner=DynOwner(payload.get("owner", "shared")),
        )
    except (TypeError, ValueError) as error:
        from hellen_harness.psi.contracts.alpha import RecordDecodeError

        raise RecordDecodeError(f"bad dyn payload: {error}") from error


def pin_from(record: LogRecord, session_id: SessionId) -> Pin:
    payload = record.payload
    try:
        return Pin(
            id=PinId(_text(payload, "pin_id")),
            session_id=session_id,
            text=_text(payload, "text"),
            author=PinAuthor(str(payload.get("author", "user"))),
            supersedes=(
                None if payload.get("supersedes") is None else PinId(str(payload["supersedes"]))
            ),
            created_at=record.at,
        )
    except (TypeError, ValueError) as error:
        from hellen_harness.psi.contracts.alpha import RecordDecodeError

        raise RecordDecodeError(f"bad pin payload: {error}") from error


def effect_from(record: LogRecord, session_id: SessionId) -> Effect:
    payload = record.payload
    try:
        return Effect(
            id=EffectId(_text(payload, "effect_id")),
            session_id=session_id,
            kind=EffectKind(_text(payload, "effect_kind")),
            path=_text(payload, "path"),
            hash=None if payload.get("hash") is None else str(payload["hash"]),
            undo_ref=None if payload.get("undo_ref") is None else str(payload["undo_ref"]),
            irreversible=bool(payload.get("irreversible", False)),
            created_at=record.at,
        )
    except (TypeError, ValueError) as error:
        from hellen_harness.psi.contracts.alpha import RecordDecodeError

        raise RecordDecodeError(f"bad effect payload: {error}") from error


def turns_from(records: tuple[LogRecord, ...], session_id: SessionId) -> tuple[Turn, ...]:
    return tuple(turn_from(record, session_id) for record in records if record.kind in TURN_KINDS)


def dyns_from(records: tuple[LogRecord, ...], session_id: SessionId) -> tuple[DynTurn, ...]:
    return tuple(dyn_from(record, session_id) for record in records if record.kind == DYN)


def pins_from(records: tuple[LogRecord, ...], session_id: SessionId) -> tuple[Pin, ...]:
    return tuple(pin_from(record, session_id) for record in records if record.kind == PIN)


def effects_from(records: tuple[LogRecord, ...], session_id: SessionId) -> tuple[Effect, ...]:
    return tuple(effect_from(record, session_id) for record in records if record.kind == EFFECT)


def active_pins(records: tuple[LogRecord, ...], session_id: SessionId) -> tuple[Pin, ...]:
    pins = pins_from(records, session_id)
    superseded = {str(pin.supersedes) for pin in pins if pin.supersedes is not None}
    return tuple(pin for pin in pins if str(pin.id) not in superseded)


def _children(turns: Sequence[Turn]) -> dict[TurnId | None, list[Turn]]:
    children: dict[TurnId | None, list[Turn]] = {}
    for turn in turns:
        children.setdefault(turn.parent_id, []).append(turn)
    for siblings in children.values():
        siblings.sort(key=lambda item: item.branch)
    return children


def line(turns: Sequence[Turn], *, tip: TurnId | None = None) -> tuple[Turn, ...]:
    if not turns:
        return ()
    by_id = {turn.id: turn for turn in turns}
    if tip is not None:
        if tip not in by_id:
            raise KeyError(tip)
        leaf = by_id[tip]
    else:
        children = _children(turns)
        leaves = [turn for turn in turns if turn.id not in children]
        leaf = max(leaves, key=lambda item: (item.created_at, item.branch))
    path: list[Turn] = []
    current: Turn | None = leaf
    while current is not None:
        path.append(current)
        current = by_id.get(current.parent_id) if current.parent_id is not None else None
    path.reverse()
    return tuple(path)


def next_branch(turns: Sequence[Turn], parent_id: TurnId | None) -> int:
    siblings = [turn.branch for turn in turns if turn.parent_id == parent_id]
    return max(siblings, default=-1) + 1


def position(turn: Turn, index: int) -> str:
    suffix = "u" if turn.author is TurnAuthor.USER else "a"
    base = f"{index}{suffix}"
    return base if turn.branch == 0 else f"{base}.{turn.branch}"


def mechanical_excerpt(text: str, limit: int = FALLBACK_LIMIT) -> str:
    stripped = " ".join(text.split())
    if len(stripped) <= limit:
        return stripped
    head = limit * 3 // 5
    tail = limit - head - 1
    return f"{stripped[:head]}…{stripped[-tail:]}"


__all__ = [
    "FALLBACK_LIMIT",
    "active_pins",
    "dyn_from",
    "dyns_from",
    "effect_from",
    "effects_from",
    "line",
    "mechanical_excerpt",
    "next_branch",
    "pin_from",
    "pins_from",
    "position",
    "turn_from",
    "turns_from",
]
