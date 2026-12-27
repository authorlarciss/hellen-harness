"""Range summaries: выбор диапазона в линии и отдельный вызов summarizer'а."""

from __future__ import annotations

import math
from collections.abc import Callable
from datetime import UTC, datetime

from hellen_harness.beta.public.context import assemble_range_prompt
from hellen_harness.beta.public.context_config import ContextConfigRepository
from hellen_harness.beta.public.history import active_pins, effects_from, line, turns_from
from hellen_harness.beta.public.line_state import LineStateRepository
from hellen_harness.beta.public.roles import RoleRepository
from hellen_harness.beta.public.summaries import SummaryRepository
from hellen_harness.psi.contracts.alpha import (
    ChatRequest,
    DynOwner,
    RoleNotFoundError,
    Session,
    SessionId,
    SessionNotFoundError,
    Snapshot,
    Summary,
    SummaryId,
    TurnId,
    UnknownSessionError,
)
from hellen_harness.psi.contracts.delta import IResponder, ISessionLog
from hellen_harness.psi.contracts.iota import frame_id, line_hash, new_summary_id


def _clock() -> datetime:
    return datetime.now(UTC)


class RangeSummaryService:
    """Сжимает выбранный диапазон, не записывая turn в сессию."""

    def __init__(
        self,
        log: ISessionLog,
        roles: RoleRepository,
        context: ContextConfigRepository,
        line_state: LineStateRepository,
        summaries: SummaryRepository,
        responder: IResponder,
        *,
        clock: Callable[[], datetime] = _clock,
    ) -> None:
        self._log = log
        self._roles = roles
        self._context = context
        self._line_state = line_state
        self._summaries = summaries
        self._responder = responder
        self._clock = clock

    async def summarize(
        self,
        session_id: SessionId,
        turn_ids: tuple[TurnId, ...],
        ratio: float,
        *,
        owner: DynOwner | str | None = None,
    ) -> Summary:
        if not math.isfinite(ratio) or not 0 < ratio < 1:
            raise ValueError("ratio must be between 0 and 1")
        if not turn_ids or len(set(turn_ids)) != len(turn_ids):
            raise ValueError("range turns must be non-empty and unique")
        resolved_owner = DynOwner.SHARED if owner is None else DynOwner.coerce(owner)
        session = await self._session(session_id)
        records = await self._log.read(session_id)
        all_turns = turns_from(records, session_id)
        tip = await self._line_state.get(session_id)
        current = line(all_turns, tip=tip)
        by_id = {turn.id: index for index, turn in enumerate(current)}
        missing = [turn for turn in turn_ids if turn not in by_id]
        if missing:
            raise ValueError("range turns are not in the current line")
        indices = sorted(by_id[turn] for turn in turn_ids)
        start, end = indices[0], indices[-1]
        if indices != list(range(start, end + 1)):
            raise ValueError("range must be contiguous in the current line")
        selected = current[start : end + 1]

        role_id = _role_id(session)
        role = await self._roles.get_role(role_id)
        if role is None:
            raise RoleNotFoundError(f"role {role_id!r} not found")
        settings = await self._context.get(session_id, session.context_mode)
        pins = active_pins(records, session_id)
        effects = effects_from(records, session_id)

        source_chars = sum(len(turn.text) for turn in selected)
        target_chars = max(1, round(source_chars * ratio))
        target_tokens = max(1, math.ceil(target_chars / 4))
        prompt = assemble_range_prompt(
            session,
            role,
            current,
            tuple(indices),
            target_chars=target_chars,
            target_tokens=target_tokens,
            ratio=ratio,
            pins=pins,
            effects=effects,
        )
        request = ChatRequest(
            session=session,
            user_turn=selected[0],
            role=role,
            history=current,
            prompt=prompt,
        )
        reply = await self._responder.respond(request)
        prefix = current[: end + 1]
        frame = frame_id(
            session_id=str(session.id),
            role=session.role,
            role_rev=session.role_rev,
            user_turn_id=str(selected[0].id),
            user_text=selected[0].text,
            history_ids=tuple(str(turn.id) for turn in prefix),
            prompt=prompt,
        )
        summary = Summary(
            id=SummaryId(str(new_summary_id())),
            text=reply.text,
            turns=tuple(turn.id for turn in selected),
            snapshot=Snapshot(
                line_hash=line_hash(prefix),
                context_mode=settings.mode,
                tip=selected[-1].id,
                frame_id=frame,
            ),
            source_session=session.id,
            created_at=self._clock(),
            ratio=ratio,
            owner=resolved_owner,
        )
        return await self._summaries.create(summary)

    async def list(
        self,
        session_id: SessionId,
        *,
        owner: DynOwner | str | None = None,
    ) -> tuple[Summary, ...]:
        return await self._summaries.list(session_id, owner=owner)

    async def _session(self, session_id: SessionId) -> Session:
        try:
            return await self._log.session(session_id)
        except UnknownSessionError as error:
            raise SessionNotFoundError(f"session {session_id!r} not found") from error


def _role_id(session: Session) -> str:
    from hellen_alphabet.psi.contracts.alpha import Address

    try:
        return Address.parse(session.role).id
    except ValueError:
        return session.role


__all__ = ["RangeSummaryService"]
