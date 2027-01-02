"""Сессии и чат-цикл: роль, политика, lease, два турна."""

from __future__ import annotations

import contextlib
import math
import os
import socket
from collections.abc import AsyncIterator, Callable, Mapping, Sequence
from dataclasses import dataclass, replace
from datetime import UTC, datetime
from typing import Any, cast
from uuid import uuid4

from hellen_alphabet.psi.contracts.alpha import Actor, Address
from hellen_axis.psi.contracts.alpha import CategoricalValue, Entity
from hellen_storage.psi.contracts.alpha import BlobRef

from hellen_harness.beta.public.approvals import ApprovalRepository
from hellen_harness.beta.public.compactions import CompactionCheckpointRepository
from hellen_harness.beta.public.context import assemble_prompt
from hellen_harness.beta.public.context_config import ContextConfigRepository
from hellen_harness.beta.public.dyn_generator import (
    DEFAULT_DYN_GENERATOR_TIMEOUT_S,
    generate_dyn_summary,
)
from hellen_harness.beta.public.history import active_pins, effects_from, line, turns_from
from hellen_harness.beta.public.identity import profile_from_entity, role_from_entity
from hellen_harness.beta.public.line_state import LineStateRepository
from hellen_harness.beta.public.locks import SessionLeaseKeeper
from hellen_harness.beta.public.policy import PolicyEngine
from hellen_harness.beta.public.profile_tools import filter_tools_for_profile
from hellen_harness.beta.public.roles import RoleRepository
from hellen_harness.beta.public.summaries import SummaryRepository
from hellen_harness.beta.public.tool_loop import ToolLoop
from hellen_harness.beta.public.usage import UsageRepository
from hellen_harness.psi.contracts.alpha import (
    AgentRole,
    ApprovalRequiredError,
    ApprovalStatus,
    BlobRefBlock,
    Budget,
    BudgetExceededError,
    ChatRequest,
    ChatResult,
    ClientId,
    CompactionCheckpoint,
    CompactionId,
    CompactionStatus,
    ContentBlock,
    ContextMode,
    ContextSettings,
    DynId,
    DynOwner,
    DynStatus,
    DynSummaryGenerator,
    DynTurn,
    Effect,
    FinishReason,
    Note,
    NoteAuthor,
    NoteId,
    Participant,
    ParticipantDisabledError,
    ParticipantKind,
    ParticipantNotAgentError,
    ParticipantNotFoundError,
    ParticipantStatus,
    Pin,
    PinAuthor,
    PinId,
    PolicyDeniedError,
    ResponderError,
    RoleNotFoundError,
    RoleStoreError,
    Session,
    SessionId,
    SessionNotFoundError,
    SessionProfile,
    Snapshot,
    Step,
    StreamEvent,
    StreamKind,
    Summary,
    TextBlock,
    TokenUsage,
    ToolCallBlock,
    ToolContext,
    ToolLoopResult,
    ToolResultBlock,
    ToolStep,
    ToolStreamKind,
    Turn,
    TurnAuthor,
    TurnId,
    TurnKind,
    TurnStatus,
    UnknownSessionError,
    UserInputStep,
)
from hellen_harness.psi.contracts.delta import IResponder, ISessionLog, IStreamingResponder
from hellen_harness.psi.contracts.iota import (
    frame_id,
    line_hash,
    new_client_id,
    new_compaction_id,
    new_note_id,
    new_pin_id,
    new_session_id,
)


def _clock() -> datetime:
    return datetime.now(UTC)


_BLOCK_TYPES = (TextBlock, BlobRefBlock, ToolCallBlock, ToolResultBlock)


def _normalize_blocks(blocks: Sequence[ContentBlock] | None) -> tuple[ContentBlock, ...]:
    if blocks is None:
        return ()
    if isinstance(blocks, _BLOCK_TYPES):
        return (blocks,)
    return tuple(blocks)


def _attachment_ref(item: BlobRef | BlobRefBlock) -> BlobRef:
    if isinstance(item, BlobRefBlock):
        return item.blob_ref
    if isinstance(item, BlobRef):
        return item
    raise ValueError("attachment must be BlobRef or BlobRefBlock")


def _user_attachments(
    attachments: Sequence[BlobRef] | None,
    blocks: tuple[ContentBlock, ...],
) -> tuple[BlobRef, ...]:
    if attachments is None:
        raw_attachments: tuple[object, ...] = ()
    elif isinstance(attachments, (BlobRef, BlobRefBlock)):
        raw_attachments = (attachments,)
    else:
        raw_attachments = tuple(attachments)
    refs: list[BlobRef] = []
    seen: set[tuple[str, str, int]] = set()
    candidates = [*raw_attachments, *(b.blob_ref for b in blocks if isinstance(b, BlobRefBlock))]
    for candidate in candidates:
        ref = _attachment_ref(candidate)  # type: ignore[arg-type]
        key = (ref.sha256, ref.media_type, ref.size)
        if key in seen:
            continue
        seen.add(key)
        refs.append(ref)
    return tuple(refs)


def _user_blocks(
    prompt: str,
    blocks: tuple[ContentBlock, ...],
    attachments: tuple[BlobRef, ...],
) -> tuple[ContentBlock, ...]:
    if blocks:
        base = blocks
        if not any(isinstance(block, TextBlock) for block in base) and prompt.strip():
            base = (TextBlock(prompt),) + base
        present = {block.blob_ref.sha256 for block in base if isinstance(block, BlobRefBlock)}
        extra = tuple(
            BlobRefBlock(blob_ref=ref) for ref in attachments if ref.sha256 not in present
        )
        return base + extra
    if not prompt.strip():
        return tuple(BlobRefBlock(blob_ref=ref) for ref in attachments)
    return (TextBlock(prompt),) + tuple(BlobRefBlock(blob_ref=ref) for ref in attachments)


@dataclass(frozen=True, slots=True)
class _RunSelection:
    participant: Participant | None
    role: Entity
    role_id: str
    effective_profile: SessionProfile
    run_session: Session
    role_override: bool
    role_identity: AgentRole | None
    profile_arg: SessionProfile | None
    exchange_id: str | None


def _coalesce_participant_selection(
    participant_id: str | None,
    target_participant_id: str | None,
) -> str | None:
    if (
        participant_id is not None
        and target_participant_id is not None
        and participant_id != target_participant_id
    ):
        raise ValueError("participant_id and target_participant_id differ")
    selected = participant_id if participant_id is not None else target_participant_id
    if selected is None:
        return None
    if (
        not isinstance(selected, str)
        or not selected.strip()
        or selected != selected.strip()
        or any(character.isspace() for character in selected)
    ):
        raise ValueError("participant_id must be a non-empty id without whitespace")
    return selected


def _resolve_exchange_id(
    exchange_id: str | None,
    *,
    participant_selected: bool,
) -> str | None:
    if exchange_id is None:
        return f"ex-{uuid4().hex}" if participant_selected else None
    if (
        not isinstance(exchange_id, str)
        or not exchange_id.strip()
        or exchange_id != exchange_id.strip()
        or any(character.isspace() for character in exchange_id)
    ):
        raise ValueError("exchange_id must be a non-empty id without whitespace")
    if not participant_selected:
        raise ValueError("exchange_id requires participant_id")
    return exchange_id


class SessionService:
    """Создание сессии и один чат-цикл; запись — только держатель lease."""

    def __init__(
        self,
        log: ISessionLog,
        roles: RoleRepository,
        policy: PolicyEngine,
        approvals: ApprovalRepository,
        usage: UsageRepository,
        context: ContextConfigRepository,
        line_state: LineStateRepository,
        summaries: SummaryRepository,
        responder: IResponder,
        *,
        clock: Callable[[], datetime] = _clock,
        host: str | None = None,
        pid: int | None = None,
        lease_ttl: int = 900,
        heartbeat_interval_s: float = 60.0,
        tool_loop: ToolLoop | None = None,
        compactions: CompactionCheckpointRepository | None = None,
        dyn_generator: DynSummaryGenerator | Callable[..., Any] | None = None,
        dyn_summary_generator: DynSummaryGenerator | Callable[..., Any] | None = None,
        dyn_generator_timeout_s: float | None = None,
        dyn_generator_timeout: float | None = None,
        dyn_summary_timeout_s: float | None = None,
        dyn_summary_generator_timeout_s: float | None = None,
    ) -> None:
        self._log = log
        self._roles = roles
        self._policy = policy
        self._approvals = approvals
        self._usage = usage
        self._context = context
        self._line_state = line_state
        self._summaries = summaries
        self._responder = responder
        self._clock = clock
        self._host = host or socket.gethostname()
        self._pid = pid if pid is not None else os.getpid()
        self._lease_ttl = lease_ttl
        self._heartbeat_interval_s = heartbeat_interval_s
        self._tool_loop = tool_loop
        self._compactions = compactions
        generator_values = [
            value for value in (dyn_generator, dyn_summary_generator) if value is not None
        ]
        if len(generator_values) == 2 and generator_values[0] is not generator_values[1]:
            raise ValueError("pass dyn_generator or dyn_summary_generator, not both")
        self._dyn_generator = generator_values[0] if generator_values else None
        timeout_values = [
            value
            for value in (
                dyn_generator_timeout_s,
                dyn_generator_timeout,
                dyn_summary_timeout_s,
                dyn_summary_generator_timeout_s,
            )
            if value is not None
        ]
        if len(set(timeout_values)) > 1:
            raise ValueError("conflicting dyn generator timeout values")
        timeout_value = timeout_values[0] if timeout_values else DEFAULT_DYN_GENERATOR_TIMEOUT_S
        if (
            isinstance(timeout_value, bool)
            or not isinstance(timeout_value, (int, float))
            or not math.isfinite(timeout_value)
            or timeout_value <= 0
        ):
            raise ValueError("dyn generator timeout must be a positive finite number")
        self._dyn_generator_timeout_s = float(timeout_value)

    @property
    def dyn_generator(self) -> DynSummaryGenerator | Callable[..., Any] | None:
        return self._dyn_generator

    @property
    def dyn_generator_timeout_s(self) -> float:
        return self._dyn_generator_timeout_s

    async def _load_compactions(
        self,
        session_id: SessionId,
    ) -> tuple[CompactionCheckpoint, ...]:
        if self._compactions is None:
            return ()
        return await self._compactions.list(session_id)

    async def _load_active_pins(
        self,
        records: tuple[Any, ...],
        session_id: SessionId,
    ) -> tuple[Pin, ...]:
        pins = list(active_pins(records, session_id))
        lister = getattr(self._log, "list_pins", None)
        if callable(lister):
            try:
                stored = await lister(session_id, active_only=True)
            except TypeError:
                stored = await lister(session_id)
            except UnknownSessionError as error:
                raise SessionNotFoundError(f"session {session_id!r} not found") from error
            existing = {str(pin.id) for pin in pins}
            for pin in stored:
                if str(pin.id) not in existing:
                    pins.append(pin)
                    existing.add(str(pin.id))
        return tuple(pins)

    async def _load_active_notes(
        self,
        session_id: SessionId,
    ) -> tuple[Note, ...]:
        lister = getattr(self._log, "list_notes", None)
        if not callable(lister):
            return ()
        try:
            stored = await lister(session_id, active_only=True)
        except TypeError:
            stored = await lister(session_id)
        except UnknownSessionError as error:
            raise SessionNotFoundError(f"session {session_id!r} not found") from error
        return tuple(stored)

    @property
    def tool_loop(self) -> ToolLoop | None:
        return self._tool_loop

    async def _select_run(
        self,
        session: Session,
        *,
        participant_id: str | None,
        target_participant_id: str | None,
        exchange_id: str | None,
    ) -> _RunSelection:
        selected_id = _coalesce_participant_selection(
            participant_id,
            target_participant_id,
        )
        participant: Participant | None = None
        if selected_id is not None:
            try:
                participant = await self._log.get_participant(
                    session.id,
                    selected_id,
                )
            except UnknownSessionError as error:
                raise SessionNotFoundError(f"session {session.id!r} not found") from error
            if participant is None:
                raise ParticipantNotFoundError(f"participant {selected_id!r} not found")
            if participant.status is not ParticipantStatus.ACTIVE:
                raise ParticipantDisabledError(f"participant {selected_id!r} is disabled")
            if participant.kind is not ParticipantKind.AGENT:
                raise ParticipantNotAgentError(f"participant {selected_id!r} is not an agent")
        resolved_exchange = _resolve_exchange_id(
            exchange_id,
            participant_selected=participant is not None,
        )
        if participant is None:
            role_id = _role_id(session)
            role = await self._roles.get_role(role_id)
            if role is None:
                raise RoleNotFoundError(f"role {role_id!r} not found")
            effective_profile = session.profile or profile_from_entity(role)
            return _RunSelection(
                participant=None,
                role=role,
                role_id=role_id,
                effective_profile=effective_profile,
                run_session=session,
                role_override=False,
                role_identity=None,
                profile_arg=None,
                exchange_id=None,
            )
        role_id = participant.role_id or _role_id(session)
        role = await self._roles.get_role(role_id)
        if role is None and participant.role_id is not None:
            try:
                parsed_role_id = Address.parse(participant.role_id).id
            except ValueError:
                parsed_role_id = None
            if parsed_role_id is not None:
                role = await self._roles.get_role(parsed_role_id)
                if role is not None:
                    role_id = parsed_role_id
        if role is None:
            raise RoleNotFoundError(f"role {role_id!r} not found")
        if participant.profile_key is not None:
            profile_role = await self._roles.get_role(participant.profile_key)
            if profile_role is not None and str(profile_role.kind) == "role":
                effective_profile = profile_from_entity(profile_role)
            elif participant.role_id is not None:
                effective_profile = profile_from_entity(role)
            else:
                effective_profile = session.profile or profile_from_entity(role)
        elif participant.role_id is not None:
            effective_profile = profile_from_entity(role)
        else:
            effective_profile = session.profile or profile_from_entity(role)
        role_override = participant.role_id is not None or participant.profile_key is not None
        run_session = (
            replace(
                session,
                role=str(role.address),
                role_rev=role.rev,
                profile=effective_profile,
            )
            if role_override
            else session
        )
        return _RunSelection(
            participant=participant,
            role=role,
            role_id=role_id,
            effective_profile=effective_profile,
            run_session=run_session,
            role_override=role_override,
            role_identity=role_from_entity(role) if role_override else None,
            profile_arg=effective_profile if role_override else None,
            exchange_id=resolved_exchange,
        )

    def _lease_keeper(
        self,
        session_id: SessionId,
        client_id: ClientId,
        participant_id: str | None = None,
    ) -> SessionLeaseKeeper:
        return SessionLeaseKeeper(
            self._log,
            session_id,
            client_id=client_id,
            host=self._host,
            pid=self._pid,
            lease_ttl=self._lease_ttl,
            heartbeat_interval_s=self._heartbeat_interval_s,
            clock=self._clock,
            participant_id=participant_id,
        )

    async def create_session(
        self,
        role_id: str,
        *,
        cwd: str | None = None,
        project: str | None = None,
        context_mode: ContextMode = ContextMode.DYNAMIC,
        budget: Budget | None = None,
        actor: Actor = Actor.USER,
        approval_id: str | None = None,
        parent_session: SessionId | None = None,
        profile: SessionProfile | None = None,
    ) -> Session:
        if cwd is not None and (not isinstance(cwd, str) or not cwd.strip()):
            raise ValueError("session cwd must be non-empty or None")
        role = await self._roles.get_role(role_id)
        if role is None:
            raise RoleNotFoundError(f"role {role_id!r} not found")
        if profile is not None and not isinstance(profile, SessionProfile):
            raise ValueError("session profile must be SessionProfile or None")
        effective_profile = profile if profile is not None else profile_from_entity(role)
        decision = await self._policy.decide(role, actor, budget)
        if not decision.allowed:
            raise PolicyDeniedError(f"role {role_id!r}: {decision.reason}")
        approval_used = False
        if decision.requires_approval:
            if approval_id is None:
                pending = await self._approvals.request(
                    role=str(role.address),
                    actor=actor,
                    cwd=cwd,
                    project=project,
                    context_mode=context_mode,
                )
                raise ApprovalRequiredError(
                    f"role {role_id!r} requires approval",
                    approval_id=pending.id,
                )
            approval = await self._approvals.get(approval_id)
            if approval is None:
                raise ApprovalRequiredError(
                    f"approval {approval_id!r} not found", approval_id=approval_id
                )
            if approval.status is ApprovalStatus.DENIED:
                raise PolicyDeniedError(f"approval {approval_id!r} denied")
            if approval.status is not ApprovalStatus.APPROVED:
                raise ApprovalRequiredError(
                    f"approval {approval_id!r} is {approval.status.value}",
                    approval_id=approval_id,
                )
            if (
                approval.role not in {role_id, str(role.address)}
                or approval.cwd != cwd
                or approval.project != project
                or approval.context_mode is not context_mode
                or approval.tool_name is not None
                or approval.tool_call_id is not None
                or approval.input_hash is not None
            ):
                raise PolicyDeniedError(f"approval {approval_id!r} does not match request")
            approval_used = True

        session = Session(
            id=new_session_id(),
            role=str(role.address),
            cwd=cwd,
            project=project,
            context_mode=context_mode,
            budget=decision.budget,
            role_rev=role.rev,
            created_at=self._clock(),
            parent_session=parent_session,
            profile=effective_profile,
        )
        created = await self._log.create_session(session)
        if approval_used and approval_id is not None:
            await self._approvals.consume(approval_id)
        return created

    @staticmethod
    def _auto_summary_owner(
        user_turn: Turn,
        agent_turn: Turn,
        participant_owner: DynOwner | None,
    ) -> DynOwner:
        if not agent_turn.owner.is_shared:
            return agent_turn.owner
        if not user_turn.owner.is_shared:
            return user_turn.owner
        if participant_owner is not None:
            return participant_owner
        return DynOwner.SHARED

    async def _maybe_generate_dyn_summary(
        self,
        session: Session,
        user_turn: Turn,
        agent_turn: Turn,
        *,
        owner: DynOwner,
        client_id: ClientId,
    ) -> DynTurn | None:
        generator = self._dyn_generator
        if generator is None:
            return None
        if session.context_mode is ContextMode.STATIC:
            return None
        if user_turn.status is not TurnStatus.COMPLETE:
            return None
        if agent_turn.status is not TurnStatus.COMPLETE:
            return None
        if agent_turn.finish_reason not in {None, FinishReason.STOP}:
            return None
        if agent_turn.parent_id != user_turn.id:
            return None
        if not (user_turn.owner.is_shared or user_turn.owner == owner) or not (
            agent_turn.owner.is_shared or agent_turn.owner == owner
        ):
            return None
        start_id = user_turn.id
        end_id = agent_turn.id
        try:
            records = await self._log.read(session.id)
            all_turns = turns_from(records, session.id)
            owner_turns = tuple(
                turn for turn in all_turns if turn.owner.is_shared or turn.owner == owner
            )
            positions = {turn.id: index for index, turn in enumerate(owner_turns)}
            start_pos = positions.get(start_id)
            end_pos = positions.get(end_id)
            if start_pos is None or end_pos is None or start_pos > end_pos:
                return None
            new_positions = set(range(start_pos, end_pos + 1))
            existing = await self._log.dyn(session.id, owner=owner)
            overlapping: list[DynTurn] = []
            for item in existing:
                if item.start_turn == start_id and item.end_turn == end_id:
                    return None
                item_start = positions.get(item.start_turn)
                item_end = positions.get(item.end_turn)
                if item_start is not None and item_end is not None:
                    item_positions = set(
                        range(min(item_start, item_end), max(item_start, item_end) + 1)
                    )
                else:
                    item_positions = set(range(item.covers_from, item.covers_to + 1))
                if new_positions & item_positions:
                    overlapping.append(item)
            supersedes: DynId | None = None
            if overlapping:
                if any(item.source is None for item in overlapping):
                    return None
                if len(overlapping) != 1:
                    return None
                supersedes = overlapping[0].id
            draft = await generate_dyn_summary(
                generator,
                session,
                (start_id, end_id),
                owner,
                timeout_s=self._dyn_generator_timeout_s,
            )
            source = draft.source or "auto"
            now = self._clock()
            dyn = await self._log.write_dyn(
                session.id,
                start_turn=start_id,
                end_turn=end_id,
                text=draft.text,
                client_id=client_id,
                now=now,
                status=draft.status,
                supersedes=supersedes,
                owner=owner,
                source=source,
                usage=draft.usage,
            )
            if draft.usage is not None:
                with contextlib.suppress(Exception):
                    await self._usage.record(
                        session.id,
                        agent_turn.id,
                        draft.usage,
                    )
            return dyn
        except Exception:
            return None

    async def _generate(
        self,
        session: Session,
        role: Entity,
        history: tuple[Turn, ...],
        user_turn: Turn,
        *,
        pins: tuple[Pin, ...],
        effects: tuple[Effect, ...],
        dyn: tuple[DynTurn, ...],
        settings: ContextSettings,
        notes: tuple[Note, ...] = (),
        summaries: tuple[Summary, ...],
        client_id: ClientId,
        compactions: tuple[CompactionCheckpoint, ...] = (),
        actor: Actor = Actor.USER,
        approval_id: str | None = None,
        role_identity: AgentRole | None = None,
        profile_arg: SessionProfile | None = None,
        participant_id: str | None = None,
        include_shared_dyn: bool = False,
        turn_kind: TurnKind | None = None,
        turn_owner: DynOwner | None = None,
        sender_participant_id: str | None = None,
        target_participant_id: str | None = None,
        exchange_id: str | None = None,
    ) -> tuple[
        Turn,
        str,
        Any,
        tuple[ToolStep, ...],
        ToolLoopResult | None,
    ]:
        prompt = assemble_prompt(
            session,
            role,
            history,
            user_turn,
            pins=pins,
            effects=effects,
            notes=notes,
            dyn=dyn,
            mode=settings.mode,
            raw_tail=settings.raw_tail,
            summaries=summaries,
            role_identity=role_identity,
            profile=profile_arg,
            participant_id=participant_id,
            include_shared_dyn=include_shared_dyn,
            compactions=compactions,
        )
        frame = frame_id(
            session_id=str(session.id),
            role=session.role,
            role_rev=session.role_rev,
            user_turn_id=str(user_turn.id),
            user_text=user_turn.text,
            history_ids=tuple(str(turn.id) for turn in history),
            prompt=prompt,
        )
        request_blocks: tuple[ContentBlock, ...] = (TextBlock(prompt),) + tuple(
            BlobRefBlock(blob_ref=ref) for ref in user_turn.attachments
        )
        effective_profile = session.profile or profile_from_entity(role)
        tool_loop_result: ToolLoopResult | None = None
        raw_steps: tuple[Any, ...] = ()
        if self._tool_loop is not None:
            request = ChatRequest(
                session=session,
                user_turn=user_turn,
                role=role,
                history=history,
                prompt=prompt,
                blocks=request_blocks,
                tools=filter_tools_for_profile(
                    tuple(self._tool_loop.dispatcher.registry.tools),
                    effective_profile,
                ),
                approval_id=approval_id,
                profile=effective_profile,
            )
            tool_loop_result = await self._tool_loop.run(
                request,
                ToolContext(
                    actor=actor,
                    scopes=_role_scopes(role),
                    session_id=session.id,
                    cwd=session.cwd,
                    role=session.role,
                    project=session.project,
                    context_mode=session.context_mode,
                    approval_id=approval_id,
                    allowed_tools=(
                        frozenset(effective_profile.tools) if effective_profile.tools else None
                    ),
                    profile=effective_profile,
                    metadata=(
                        {
                            "owner": f"participant:{participant_id}",
                            "participant_id": participant_id,
                        }
                        if participant_id is not None
                        else {}
                    ),
                ),
            )
            if tool_loop_result.reply is None:
                raise ResponderError("tool loop returned no final reply")
            reply = tool_loop_result.reply
            usage = tool_loop_result.usage
            raw_steps = tool_loop_result.steps
        else:
            request = ChatRequest(
                session=session,
                user_turn=user_turn,
                role=role,
                history=history,
                prompt=prompt,
                blocks=request_blocks,
                approval_id=approval_id,
                profile=effective_profile,
            )
            reply = await self._responder.respond(request)
            usage = reply.usage
        agent_turn = await self._log.append_turn(
            session.id,
            author=TurnAuthor.AGENT,
            text=reply.text,
            now=self._clock(),
            client_id=client_id,
            parent_id=user_turn.id,
            frame_id=frame,
            kind=turn_kind,
            owner=turn_owner,
            sender_participant_id=sender_participant_id,
            target_participant_id=target_participant_id,
            exchange_id=exchange_id,
        )
        tool_steps: tuple[ToolStep, ...] = ()
        if raw_steps:
            appended_steps = await self._log.append_steps(
                session.id,
                agent_turn.id,
                raw_steps,
                client_id=client_id,
                now=self._clock(),
                exchange_id=exchange_id,
            )
            tool_steps = tuple(step for step in appended_steps if isinstance(step, ToolStep))
        if usage is not None:
            await self._usage.record(session.id, agent_turn.id, usage)
        return agent_turn, frame, usage, tool_steps, tool_loop_result

    async def edit_user(
        self,
        session_id: SessionId,
        turn_id: TurnId,
        text: str,
        *,
        actor: Actor = Actor.USER,
        approval_id: str | None = None,
    ) -> ChatResult:
        session = await self.session(session_id)
        records = await self._log.read(session_id)
        turns = turns_from(records, session_id)
        target = next((turn for turn in turns if turn.id == turn_id), None)
        if target is None:
            raise KeyError(f"unknown turn: {turn_id}")
        if target.author is not TurnAuthor.USER:
            raise ValueError("edit requires a user turn")
        role_id = _role_id(session)
        role = await self._roles.get_role(role_id)
        if role is None:
            raise RoleNotFoundError(f"role {role_id!r} not found")
        history = line(turns, tip=target.parent_id) if target.parent_id is not None else ()
        pins = await self._load_active_pins(records, session_id)
        effects = effects_from(records, session_id)
        notes = await self._load_active_notes(session_id)
        dyn = await self._log.dyn(session_id)
        settings = await self._context.get(session_id, session.context_mode)
        summaries = await self._summaries.list(session_id)
        compactions = await self._load_compactions(session_id)
        decision = await self._policy.decide(role, actor, session.budget)
        if not decision.allowed:
            raise PolicyDeniedError(f"role {role_id!r}: {decision.reason}")

        now = self._clock()
        client_id = new_client_id()
        async with self._lease_keeper(session_id, client_id):
            new_user = await self._log.append_turn(
                session_id,
                author=TurnAuthor.USER,
                text=text,
                now=now,
                client_id=client_id,
                parent_id=target.parent_id,
                attachments=target.attachments,
            )
            agent_turn, frame, usage, tool_steps, tool_loop_result = await self._generate(
                session,
                role,
                history,
                new_user,
                pins=pins,
                effects=effects,
                notes=notes,
                dyn=dyn,
                settings=settings,
                summaries=summaries,
                client_id=client_id,
                compactions=compactions,
                actor=actor,
                approval_id=approval_id,
            )
            await self._line_state.set(session_id, agent_turn.id)
            await self._maybe_generate_dyn_summary(
                session,
                new_user,
                agent_turn,
                owner=self._auto_summary_owner(
                    new_user,
                    agent_turn,
                    None,
                ),
                client_id=client_id,
            )
        return ChatResult(
            user_turn=new_user,
            agent_turn=agent_turn,
            frame_id=frame,
            usage=usage,
            tool_steps=tool_steps,
            tool_loop=tool_loop_result,
        )

    async def regenerate(
        self,
        session_id: SessionId,
        turn_id: TurnId,
        *,
        actor: Actor = Actor.USER,
        approval_id: str | None = None,
        participant_id: str | None = None,
        target_participant_id: str | None = None,
        exchange_id: str | None = None,
    ) -> ChatResult:
        session = await self.session(session_id)
        selection = await self._select_run(
            session,
            participant_id=participant_id,
            target_participant_id=target_participant_id,
            exchange_id=exchange_id,
        )
        role_id = selection.role_id
        role = selection.role
        run_session = selection.run_session
        is_participant = selection.participant is not None
        participant_owner = (
            DynOwner.participant(selection.participant.participant_id)
            if selection.participant is not None
            else None
        )
        records = await self._log.read(session_id)
        turns = turns_from(records, session_id)
        target = next((turn for turn in turns if turn.id == turn_id), None)
        if target is None:
            raise KeyError(f"unknown turn: {turn_id}")
        if target.author is not TurnAuthor.AGENT or target.parent_id is None:
            raise ValueError("regenerate requires an agent turn with a user parent")
        user_turn = next((turn for turn in turns if turn.id == target.parent_id), None)
        if user_turn is None or user_turn.author is not TurnAuthor.USER:
            raise ValueError("regenerate parent must be a user turn")
        history_full = (
            line(turns, tip=user_turn.parent_id) if user_turn.parent_id is not None else ()
        )
        history = (
            tuple(
                turn
                for turn in history_full
                if participant_owner is not None
                and (turn.owner.is_shared or turn.owner == participant_owner)
            )
            if is_participant
            else history_full
        )
        pins = await self._load_active_pins(records, session_id)
        effects = effects_from(records, session_id)
        notes = await self._load_active_notes(session_id)
        dyn = await self._log.dyn(session_id)
        settings = await self._context.get(session_id, session.context_mode)
        summaries = await self._summaries.list(session_id)
        compactions = await self._load_compactions(session_id)
        decision = await self._policy.decide(role, actor, session.budget)
        if not decision.allowed:
            raise PolicyDeniedError(f"role {role_id!r}: {decision.reason}")
        resolved_exchange = selection.exchange_id
        if is_participant and exchange_id is None and user_turn.exchange_id is not None:
            resolved_exchange = user_turn.exchange_id

        client_id = new_client_id()
        async with self._lease_keeper(
            session_id,
            client_id,
            participant_id=(
                selection.participant.participant_id if selection.participant is not None else None
            ),
        ):
            (
                agent_turn,
                frame,
                usage,
                tool_steps,
                tool_loop_result,
            ) = await self._generate(
                run_session if is_participant else session,
                role,
                history,
                user_turn,
                pins=pins,
                effects=effects,
                notes=notes,
                dyn=dyn,
                settings=settings,
                summaries=summaries,
                client_id=client_id,
                compactions=compactions,
                actor=actor,
                approval_id=approval_id,
                role_identity=selection.role_identity,
                profile_arg=selection.profile_arg,
                participant_id=(
                    selection.participant.participant_id
                    if selection.participant is not None
                    else None
                ),
                include_shared_dyn=is_participant,
                turn_kind=TurnKind.AGENT_RUN if is_participant else None,
                turn_owner=DynOwner.SHARED if is_participant else None,
                sender_participant_id=(
                    selection.participant.participant_id
                    if selection.participant is not None
                    else None
                ),
                target_participant_id="user" if is_participant else None,
                exchange_id=resolved_exchange if is_participant else None,
            )
            await self._line_state.set(session_id, agent_turn.id)
            await self._maybe_generate_dyn_summary(
                session,
                user_turn,
                agent_turn,
                owner=self._auto_summary_owner(
                    user_turn,
                    agent_turn,
                    participant_owner,
                ),
                client_id=client_id,
            )
        return ChatResult(
            user_turn=user_turn,
            agent_turn=agent_turn,
            frame_id=frame,
            usage=usage,
            tool_steps=tool_steps,
            tool_loop=tool_loop_result,
        )

    async def send(
        self,
        session_id: SessionId,
        text: str,
        *,
        actor: Actor = Actor.USER,
        approval_id: str | None = None,
        blocks: Sequence[ContentBlock] | None = None,
        attachments: Sequence[BlobRef] | None = None,
        participant_id: str | None = None,
        target_participant_id: str | None = None,
        exchange_id: str | None = None,
    ) -> ChatResult:
        """Один запрос/ответ без SSE; для обычного HTTP."""
        normalized_blocks = _normalize_blocks(blocks)
        turn_attachments = _user_attachments(attachments, normalized_blocks)
        try:
            session = await self._log.session(session_id)
        except UnknownSessionError as error:
            raise SessionNotFoundError(f"session {session_id!r} not found") from error
        selection = await self._select_run(
            session,
            participant_id=participant_id,
            target_participant_id=target_participant_id,
            exchange_id=exchange_id,
        )
        participant = selection.participant
        is_participant = participant is not None
        role_id = selection.role_id
        role = selection.role
        effective_profile = selection.effective_profile
        run_session = selection.run_session
        participant_owner = (
            DynOwner.participant(participant.participant_id) if participant is not None else None
        )

        records = await self._log.read(session_id)
        tip = await self._line_state.get(session_id)
        all_turns = line(turns_from(records, session_id), tip=tip)
        turns = (
            tuple(
                turn
                for turn in all_turns
                if participant_owner is not None
                and (turn.owner.is_shared or turn.owner == participant_owner)
            )
            if is_participant
            else all_turns
        )
        pins = await self._load_active_pins(records, session_id)
        effects = effects_from(records, session_id)
        notes = await self._load_active_notes(session_id)
        dyn = await self._log.dyn(session_id)
        settings = await self._context.get(session_id, session.context_mode)
        summaries = await self._summaries.list(session_id)
        compactions = await self._load_compactions(session_id)
        decision = await self._policy.decide(role, actor, session.budget)
        if not decision.allowed:
            raise PolicyDeniedError(f"role {role_id!r}: {decision.reason}")
        budget_turn_count = len(all_turns) if is_participant else len(turns)
        if (
            session.budget is not None
            and session.budget.turns is not None
            and budget_turn_count >= session.budget.turns
        ):
            raise BudgetExceededError(f"session {session_id!r} turns budget exhausted")
        if session.budget is not None and session.budget.tokens_in is not None:
            used = await self._usage.total_for_session(session_id)
            if used >= session.budget.tokens_in:
                raise BudgetExceededError(f"session {session_id!r} token budget exhausted")

        now = self._clock()
        client_id = new_client_id()
        async with self._lease_keeper(
            session_id,
            client_id,
            participant_id=(participant.participant_id if participant is not None else None),
        ):
            parent = turns[-1].id if turns else None
            user_turn = await self._log.append_turn(
                session_id,
                author=TurnAuthor.USER,
                text=text,
                now=now,
                client_id=client_id,
                parent_id=parent,
                attachments=turn_attachments,
                kind=TurnKind.USER_MESSAGE if is_participant else None,
                owner=DynOwner.SHARED if is_participant else None,
                sender_participant_id="user" if is_participant else None,
                target_participant_id=(
                    participant.participant_id if participant is not None else None
                ),
                exchange_id=selection.exchange_id if is_participant else None,
            )
            prompt = assemble_prompt(
                run_session,
                role,
                turns,
                user_turn,
                pins=pins,
                effects=effects,
                notes=notes,
                dyn=dyn,
                mode=settings.mode,
                raw_tail=settings.raw_tail,
                summaries=summaries,
                role_identity=selection.role_identity,
                profile=selection.profile_arg,
                participant_id=(participant.participant_id if participant is not None else None),
                include_shared_dyn=is_participant,
                compactions=compactions,
            )
            frame = frame_id(
                session_id=str(session.id),
                role=run_session.role,
                role_rev=run_session.role_rev,
                user_turn_id=str(user_turn.id),
                user_text=user_turn.text,
                history_ids=tuple(str(turn.id) for turn in turns),
                prompt=prompt,
            )
            request_blocks = _user_blocks(prompt, normalized_blocks, turn_attachments)
            request = ChatRequest(
                session=run_session,
                user_turn=user_turn,
                role=role,
                history=turns,
                prompt=prompt,
                blocks=request_blocks,
                tools=(
                    filter_tools_for_profile(
                        tuple(self._tool_loop.dispatcher.registry.tools),
                        effective_profile,
                    )
                    if self._tool_loop is not None
                    else ()
                ),
                approval_id=approval_id,
                profile=effective_profile,
            )
            tool_loop_result: ToolLoopResult | None = None
            if self._tool_loop is not None:
                tool_loop_result = await self._tool_loop.run(
                    request,
                    ToolContext(
                        actor=actor,
                        scopes=_role_scopes(role),
                        session_id=session_id,
                        cwd=run_session.cwd,
                        role=run_session.role,
                        project=run_session.project,
                        context_mode=run_session.context_mode,
                        approval_id=approval_id,
                        allowed_tools=(
                            frozenset(effective_profile.tools) if effective_profile.tools else None
                        ),
                        profile=effective_profile,
                        metadata=(
                            {
                                "owner": str(participant_owner),
                                "participant_id": participant.participant_id,
                            }
                            if participant is not None and participant_owner is not None
                            else {}
                        ),
                    ),
                )
                if tool_loop_result.reply is None:
                    raise ResponderError("tool loop returned no final reply")
                reply = tool_loop_result.reply
                usage = tool_loop_result.usage
                tool_steps = tool_loop_result.steps
            else:
                reply = await self._responder.respond(request)
                usage = reply.usage
                tool_steps = ()
            agent_turn = await self._log.append_turn(
                session_id,
                author=TurnAuthor.AGENT,
                text=reply.text,
                now=self._clock(),
                client_id=client_id,
                parent_id=user_turn.id,
                frame_id=frame,
                kind=TurnKind.AGENT_RUN if is_participant else None,
                owner=DynOwner.SHARED if is_participant else None,
                sender_participant_id=(
                    participant.participant_id if participant is not None else None
                ),
                target_participant_id="user" if is_participant else None,
                exchange_id=selection.exchange_id if is_participant else None,
            )
            if tool_loop_result is not None and tool_steps:
                appended_steps = await self._log.append_steps(
                    session_id,
                    agent_turn.id,
                    tool_steps,
                    client_id=client_id,
                    now=self._clock(),
                    exchange_id=selection.exchange_id if is_participant else None,
                )
                tool_steps = tuple(step for step in appended_steps if isinstance(step, ToolStep))
            if usage is not None:
                await self._usage.record(session_id, agent_turn.id, usage)
            await self._line_state.set(session_id, agent_turn.id)
            await self._maybe_generate_dyn_summary(
                session,
                user_turn,
                agent_turn,
                owner=self._auto_summary_owner(
                    user_turn,
                    agent_turn,
                    participant_owner,
                ),
                client_id=client_id,
            )

        return ChatResult(
            user_turn=user_turn,
            agent_turn=agent_turn,
            frame_id=frame,
            usage=usage,
            tool_steps=tool_steps,
            tool_loop=tool_loop_result,
        )

    async def send_stream(
        self,
        session_id: SessionId,
        text: str,
        *,
        actor: Actor = Actor.USER,
        approval_id: str | None = None,
        blocks: Sequence[ContentBlock] | None = None,
        attachments: Sequence[BlobRef] | None = None,
        tool_loop: ToolLoop | None = None,
        participant_id: str | None = None,
        target_participant_id: str | None = None,
        exchange_id: str | None = None,
    ) -> AsyncIterator[StreamEvent]:
        """Поток: user-turn → delta* → agent-turn; lease держится до конца."""
        normalized_blocks = _normalize_blocks(blocks)
        turn_attachments = _user_attachments(attachments, normalized_blocks)
        try:
            session = await self._log.session(session_id)
        except UnknownSessionError as error:
            raise SessionNotFoundError(f"session {session_id!r} not found") from error
        selection = await self._select_run(
            session,
            participant_id=participant_id,
            target_participant_id=target_participant_id,
            exchange_id=exchange_id,
        )
        participant = selection.participant
        is_participant = participant is not None
        role_id = selection.role_id
        role = selection.role
        effective_profile = selection.effective_profile
        run_session = selection.run_session
        participant_owner = (
            DynOwner.participant(participant.participant_id) if participant is not None else None
        )

        records = await self._log.read(session_id)
        tip = await self._line_state.get(session_id)
        all_turns = line(turns_from(records, session_id), tip=tip)
        turns = (
            tuple(
                turn
                for turn in all_turns
                if participant_owner is not None
                and (turn.owner.is_shared or turn.owner == participant_owner)
            )
            if is_participant
            else all_turns
        )
        pins = await self._load_active_pins(records, session_id)
        effects = effects_from(records, session_id)
        notes = await self._load_active_notes(session_id)
        dyn = await self._log.dyn(session_id)
        settings = await self._context.get(session_id, session.context_mode)
        summaries = await self._summaries.list(session_id)
        compactions = await self._load_compactions(session_id)
        decision = await self._policy.decide(role, actor, session.budget)
        if not decision.allowed:
            raise PolicyDeniedError(f"role {role_id!r}: {decision.reason}")
        # Approval применён при создании сессии; турны его не переспрашивают.
        budget_turn_count = len(all_turns) if is_participant else len(turns)
        if (
            session.budget is not None
            and session.budget.turns is not None
            and budget_turn_count >= session.budget.turns
        ):
            raise BudgetExceededError(f"session {session_id!r} turns budget exhausted")
        if session.budget is not None and session.budget.tokens_in is not None:
            used = await self._usage.total_for_session(session_id)
            if used >= session.budget.tokens_in:
                raise BudgetExceededError(f"session {session_id!r} token budget exhausted")

        now = self._clock()
        client_id = new_client_id()
        async with self._lease_keeper(
            session_id,
            client_id,
            participant_id=(participant.participant_id if participant is not None else None),
        ):
            parent = turns[-1].id if turns else None
            user_turn = await self._log.append_turn(
                session_id,
                author=TurnAuthor.USER,
                text=text,
                now=now,
                client_id=client_id,
                parent_id=parent,
                attachments=turn_attachments,
                kind=TurnKind.USER_MESSAGE if is_participant else None,
                owner=DynOwner.SHARED if is_participant else None,
                sender_participant_id="user" if is_participant else None,
                target_participant_id=(
                    participant.participant_id if participant is not None else None
                ),
                exchange_id=selection.exchange_id if is_participant else None,
            )
            prompt = assemble_prompt(
                run_session,
                role,
                turns,
                user_turn,
                pins=pins,
                effects=effects,
                notes=notes,
                dyn=dyn,
                mode=settings.mode,
                raw_tail=settings.raw_tail,
                summaries=summaries,
                role_identity=selection.role_identity,
                profile=selection.profile_arg,
                participant_id=(participant.participant_id if participant is not None else None),
                include_shared_dyn=is_participant,
                compactions=compactions,
            )
            frame = frame_id(
                session_id=str(session.id),
                role=run_session.role,
                role_rev=run_session.role_rev,
                user_turn_id=str(user_turn.id),
                user_text=user_turn.text,
                history_ids=tuple(str(turn.id) for turn in turns),
                prompt=prompt,
            )
            effective_loop = tool_loop if tool_loop is not None else self._tool_loop
            request_blocks = _user_blocks(prompt, normalized_blocks, turn_attachments)
            request = ChatRequest(
                session=run_session,
                user_turn=user_turn,
                role=role,
                history=turns,
                prompt=prompt,
                blocks=request_blocks,
                tools=(
                    filter_tools_for_profile(
                        tuple(effective_loop.dispatcher.registry.tools),
                        effective_profile,
                    )
                    if effective_loop is not None
                    else ()
                ),
                approval_id=approval_id,
                profile=effective_profile,
            )
            yield StreamEvent(StreamKind.USER, turn=user_turn)

            if effective_loop is not None:
                context = ToolContext(
                    actor=actor,
                    scopes=_role_scopes(role),
                    session_id=session_id,
                    cwd=run_session.cwd,
                    role=run_session.role,
                    project=run_session.project,
                    context_mode=run_session.context_mode,
                    approval_id=approval_id,
                    allowed_tools=(
                        frozenset(effective_profile.tools) if effective_profile.tools else None
                    ),
                    profile=effective_profile,
                    metadata=(
                        {
                            "owner": str(participant_owner),
                            "participant_id": participant.participant_id,
                        }
                        if participant is not None and participant_owner is not None
                        else {}
                    ),
                )
                stream = effective_loop.stream(request, context)
                tool_result: ToolLoopResult | None = None
                try:
                    async for tool_event in stream:
                        if tool_event.kind is ToolStreamKind.DELTA:
                            yield StreamEvent(StreamKind.DELTA, text=tool_event.text)
                        elif tool_event.kind is ToolStreamKind.TOOL_CALL:
                            yield StreamEvent(
                                StreamKind.TOOL_CALL,
                                tool_call=tool_event.tool_call,
                            )
                        elif tool_event.kind is ToolStreamKind.TOOL_RESULT:
                            yield StreamEvent(
                                StreamKind.TOOL_RESULT,
                                tool_call=tool_event.tool_call,
                                tool_result=tool_event.tool_result,
                            )
                        elif tool_event.kind is ToolStreamKind.ERROR:
                            # Tool loop already owns failed-tool/approval policy;
                            # stream the error event without mutating turn state.
                            yield StreamEvent(
                                StreamKind.ERROR,
                                error=tool_event.error or "tool loop failed",
                                approval_id=tool_event.approval_id,
                                stop_reason=tool_event.stop_reason,
                            )
                            return
                        elif tool_event.kind is ToolStreamKind.DONE:
                            tool_result = tool_event.result
                finally:
                    close = getattr(stream, "aclose", None)
                    if callable(close):
                        await close()
                if tool_result is None or tool_result.reply is None:
                    raise ResponderError("tool loop returned no final reply")
                reply_text = tool_result.text
                usage = tool_result.usage
                tool_steps = tool_result.steps
            else:
                parts: list[str] = []
                usage = None
                if isinstance(self._responder, IStreamingResponder):
                    async for chunk in self._responder.stream(request):
                        if chunk.usage is not None:
                            usage = chunk.usage
                        if chunk.text:
                            parts.append(chunk.text)
                            yield StreamEvent(StreamKind.DELTA, text=chunk.text)
                else:
                    reply = await self._responder.respond(request)
                    parts.append(reply.text)
                    usage = reply.usage
                    yield StreamEvent(StreamKind.DELTA, text=reply.text)
                reply_text = "".join(parts)
                if not reply_text.strip():
                    raise ResponderError("responder returned empty stream")
                tool_steps = ()

            agent_turn = await self._log.append_turn(
                session_id,
                author=TurnAuthor.AGENT,
                text=reply_text,
                now=self._clock(),
                client_id=client_id,
                parent_id=user_turn.id,
                frame_id=frame,
                kind=TurnKind.AGENT_RUN if is_participant else None,
                owner=DynOwner.SHARED if is_participant else None,
                sender_participant_id=(
                    participant.participant_id if participant is not None else None
                ),
                target_participant_id="user" if is_participant else None,
                exchange_id=selection.exchange_id if is_participant else None,
            )
            if tool_steps:
                await self._log.append_steps(
                    session_id,
                    agent_turn.id,
                    tool_steps,
                    client_id=client_id,
                    now=self._clock(),
                    exchange_id=selection.exchange_id if is_participant else None,
                )
            if usage is not None:
                await self._usage.record(session_id, agent_turn.id, usage)
            await self._line_state.set(session_id, agent_turn.id)
            await self._maybe_generate_dyn_summary(
                session,
                user_turn,
                agent_turn,
                owner=self._auto_summary_owner(
                    user_turn,
                    agent_turn,
                    participant_owner,
                ),
                client_id=client_id,
            )
            yield StreamEvent(
                StreamKind.DONE,
                turn=agent_turn,
                frame_id=frame,
                usage=usage,
            )

    async def get_participant(
        self,
        session_id: SessionId,
        participant_id: str,
    ) -> Participant | None:
        try:
            return await self._log.get_participant(session_id, participant_id)
        except UnknownSessionError as error:
            raise SessionNotFoundError(f"session {session_id!r} not found") from error

    async def participants(
        self,
        session_id: SessionId,
        *,
        include_implicit_legacy: bool = True,
    ) -> tuple[Participant, ...]:
        try:
            return await self._log.list_participants(
                session_id,
                include_implicit_legacy=include_implicit_legacy,
            )
        except UnknownSessionError as error:
            raise SessionNotFoundError(f"session {session_id!r} not found") from error

    async def append_participant(
        self,
        session_id: SessionId,
        participant: Participant,
    ) -> Participant:
        try:
            await self._log.session(session_id)
        except UnknownSessionError as error:
            raise SessionNotFoundError(f"session {session_id!r} not found") from error
        if participant.session_id != session_id:
            raise ValueError("participant session_id does not match session")
        client_id = new_client_id()
        now = self._clock()
        async with self._lease_keeper(session_id, client_id):
            appended = await self._log.append_participant(
                session_id,
                participant,
                client_id=client_id,
                now=now,
            )
        return appended

    async def update_participant_status(
        self,
        session_id: SessionId,
        participant_id: str,
        status: ParticipantStatus | str,
    ) -> Participant:
        try:
            await self._log.session(session_id)
        except UnknownSessionError as error:
            raise SessionNotFoundError(f"session {session_id!r} not found") from error
        client_id = new_client_id()
        now = self._clock()
        async with self._lease_keeper(session_id, client_id):
            updated = await self._log.update_participant_status(
                session_id,
                participant_id,
                status,
                client_id=client_id,
                now=now,
            )
        return updated

    async def update_participant(
        self,
        session_id: SessionId,
        participant_id: str,
        status: ParticipantStatus | str | None = None,
        metadata: Mapping[str, Any] | None = None,
    ) -> Participant:
        try:
            await self._log.session(session_id)
        except UnknownSessionError as error:
            raise SessionNotFoundError(f"session {session_id!r} not found") from error
        client_id = new_client_id()
        now = self._clock()
        async with self._lease_keeper(session_id, client_id):
            updated = await self._log.update_participant(
                session_id,
                participant_id,
                status=status,
                metadata=metadata,
                client_id=client_id,
                now=now,
            )
        return updated

    async def append_pin(
        self,
        session_id: SessionId,
        pin: Pin | str,
        *,
        pin_id: PinId | None = None,
        author: PinAuthor | str = PinAuthor.USER,
        supersedes: PinId | str | None = None,
        owner: DynOwner | str | None = None,
    ) -> Pin:
        try:
            await self._log.session(session_id)
        except UnknownSessionError as error:
            raise SessionNotFoundError(f"session {session_id!r} not found") from error
        if isinstance(pin, Pin):
            if pin.session_id != session_id:
                raise ValueError("pin session_id does not match session")
            if owner is not None and DynOwner.coerce(owner) != pin.owner:
                raise ValueError("pin owner conflicts with existing Pin")
            resolved_pin = pin
        else:
            if not isinstance(pin, str) or not pin.strip():
                raise ValueError("pin text must be non-empty")
            resolved_owner = DynOwner.SHARED if owner is None else DynOwner.coerce(owner)
            resolved_supersedes: PinId | None = (
                None if supersedes is None else PinId(str(supersedes))
            )
            resolved_pin = Pin(
                id=pin_id if pin_id is not None else new_pin_id(),
                session_id=session_id,
                text=pin,
                created_at=self._clock(),
                author=author if isinstance(author, PinAuthor) else PinAuthor(author),
                supersedes=resolved_supersedes,
                owner=resolved_owner,
            )
        client_id = new_client_id()
        now = self._clock()
        async with self._lease_keeper(session_id, client_id):
            appended = await self._log.append_pin(
                session_id,
                resolved_pin,
                client_id=client_id,
                now=now,
            )
        return appended

    async def write_pin(
        self,
        session_id: SessionId,
        text: str,
        *,
        pin_id: PinId | None = None,
        author: PinAuthor | str = PinAuthor.USER,
        supersedes: PinId | str | None = None,
        owner: DynOwner | str | None = None,
    ) -> Pin:
        return await self.append_pin(
            session_id,
            text,
            pin_id=pin_id,
            author=author,
            supersedes=supersedes,
            owner=owner,
        )

    async def pins(
        self,
        session_id: SessionId,
        *,
        owner: DynOwner | str | None = None,
        active_only: bool = True,
    ) -> tuple[Pin, ...]:
        try:
            return await self._log.list_pins(
                session_id,
                owner=owner,
                active_only=active_only,
            )
        except UnknownSessionError as error:
            raise SessionNotFoundError(f"session {session_id!r} not found") from error

    async def list_pins(
        self,
        session_id: SessionId,
        *,
        owner: DynOwner | str | None = None,
        active_only: bool = True,
    ) -> tuple[Pin, ...]:
        return await self.pins(
            session_id,
            owner=owner,
            active_only=active_only,
        )

    async def get_pin(self, session_id: SessionId, pin_id: PinId) -> Pin | None:
        try:
            return await self._log.get_pin(session_id, pin_id)
        except UnknownSessionError as error:
            raise SessionNotFoundError(f"session {session_id!r} not found") from error

    async def append_note(
        self,
        session_id: SessionId,
        note: Note | str,
        *,
        note_id: NoteId | None = None,
        author: NoteAuthor | str = NoteAuthor.AGENT,
        supersedes: NoteId | str | None = None,
        owner: DynOwner | str | None = None,
        updated_at: datetime | None = None,
    ) -> Note:
        try:
            await self._log.session(session_id)
        except UnknownSessionError as error:
            raise SessionNotFoundError(f"session {session_id!r} not found") from error
        if isinstance(note, Note):
            if note.session_id != session_id:
                raise ValueError("note session_id does not match session")
            if owner is not None and DynOwner.coerce(owner) != note.owner:
                raise ValueError("note owner conflicts with existing Note")
            if updated_at is not None and updated_at != note.updated_at:
                raise ValueError("note updated_at conflicts with existing Note")
            resolved_note = note
        else:
            if not isinstance(note, str) or not note.strip():
                raise ValueError("note text must be non-empty")
            resolved_owner = DynOwner.SHARED if owner is None else DynOwner.coerce(owner)
            resolved_supersedes = None if supersedes is None else NoteId(str(supersedes))
            resolved_author = author if isinstance(author, NoteAuthor) else NoteAuthor(author)
            now = self._clock()
            resolved_note = Note(
                id=note_id if note_id is not None else new_note_id(),
                session_id=session_id,
                text=note,
                created_at=now,
                updated_at=updated_at or now,
                author=resolved_author,
                supersedes=resolved_supersedes,
                owner=resolved_owner,
            )
        client_id = new_client_id()
        now = self._clock()
        async with self._lease_keeper(session_id, client_id):
            appended = await self._log.append_note(
                session_id,
                resolved_note,
                client_id=client_id,
                now=now,
            )
        return appended

    async def write_note(
        self,
        session_id: SessionId,
        note: Note | str,
        *,
        note_id: NoteId | None = None,
        author: NoteAuthor | str = NoteAuthor.AGENT,
        supersedes: NoteId | str | None = None,
        owner: DynOwner | str | None = None,
        updated_at: datetime | None = None,
    ) -> Note:
        return await self.append_note(
            session_id,
            note,
            note_id=note_id,
            author=author,
            supersedes=supersedes,
            owner=owner,
            updated_at=updated_at,
        )

    async def create_note(
        self,
        session_id: SessionId,
        note: Note | str,
        *,
        note_id: NoteId | None = None,
        author: NoteAuthor | str = NoteAuthor.AGENT,
        supersedes: NoteId | str | None = None,
        owner: DynOwner | str | None = None,
        updated_at: Any | None = None,
    ) -> Note:
        return await self.append_note(
            session_id,
            note,
            note_id=note_id,
            author=author,
            supersedes=supersedes,
            owner=owner,
            updated_at=updated_at,
        )

    async def notes(
        self,
        session_id: SessionId,
        *,
        owner: DynOwner | str | None = None,
        active_only: bool = True,
    ) -> tuple[Note, ...]:
        try:
            lister = getattr(self._log, "list_notes", None)
            if not callable(lister):
                return ()
            return cast(
                tuple[Note, ...],
                await lister(
                    session_id,
                    owner=owner,
                    active_only=active_only,
                ),
            )
        except UnknownSessionError as error:
            raise SessionNotFoundError(f"session {session_id!r} not found") from error

    async def list_notes(
        self,
        session_id: SessionId,
        *,
        owner: DynOwner | str | None = None,
        active_only: bool = True,
    ) -> tuple[Note, ...]:
        return await self.notes(session_id, owner=owner, active_only=active_only)

    async def get_note(
        self,
        session_id: SessionId,
        note_id: NoteId,
        *,
        owner: DynOwner | str | None = None,
    ) -> Note | None:
        try:
            getter = getattr(self._log, "get_note", None)
            if not callable(getter):
                return None
            try:
                return cast(Note | None, await getter(session_id, note_id, owner=owner))
            except TypeError:
                return cast(Note | None, await getter(session_id, note_id))
        except UnknownSessionError as error:
            raise SessionNotFoundError(f"session {session_id!r} not found") from error

    async def update_note(
        self,
        session_id: SessionId,
        note_id: NoteId,
        text: str | None = None,
        *,
        owner: DynOwner | str | None = None,
    ) -> Note:
        try:
            await self._log.session(session_id)
        except UnknownSessionError as error:
            raise SessionNotFoundError(f"session {session_id!r} not found") from error
        updater = getattr(self._log, "update_note", None)
        if not callable(updater):
            raise RoleStoreError("note update is not supported by session log")
        if text is not None and (not isinstance(text, str) or not text.strip()):
            raise ValueError("note text must be non-empty")
        client_id = new_client_id()
        now = self._clock()
        async with self._lease_keeper(session_id, client_id):
            result = cast(
                Note,
                await updater(
                    session_id,
                    note_id,
                    text,
                    owner=owner,
                    client_id=client_id,
                    now=now,
                ),
            )
        return result

    async def revise_note(
        self,
        session_id: SessionId,
        note_id: NoteId,
        text: str,
        *,
        new_id: NoteId | None = None,
        author: NoteAuthor | str | None = None,
        owner: DynOwner | str | None = None,
    ) -> Note:
        if not isinstance(text, str) or not text.strip():
            raise ValueError("note text must be non-empty")
        try:
            await self._log.session(session_id)
        except UnknownSessionError as error:
            raise SessionNotFoundError(f"session {session_id!r} not found") from error
        client_id = new_client_id()
        now = self._clock()
        async with self._lease_keeper(session_id, client_id):
            target = await self.get_note(session_id, note_id)
            if target is None:
                raise KeyError(f"unknown note: {note_id}")
            if owner is not None and target.owner != DynOwner.coerce(owner):
                raise ValueError(f"note {note_id!r} belongs to another owner")
            resolved_author = (
                target.author
                if author is None
                else (author if isinstance(author, NoteAuthor) else NoteAuthor(author))
            )
            replacement = Note(
                id=new_id if new_id is not None else new_note_id(),
                session_id=session_id,
                text=text,
                created_at=now,
                updated_at=now,
                author=resolved_author,
                supersedes=target.id,
                owner=target.owner,
            )
            appended = await self._log.append_note(
                session_id,
                replacement,
                client_id=client_id,
                now=now,
            )
        return appended

    async def supersede_note(
        self,
        session_id: SessionId,
        note_id: NoteId,
        text: str,
        *,
        new_id: NoteId | None = None,
        author: NoteAuthor | str | None = None,
        owner: DynOwner | str | None = None,
    ) -> Note:
        return await self.revise_note(
            session_id,
            note_id,
            text,
            new_id=new_id,
            author=author,
            owner=owner,
        )

    async def create_compaction_checkpoint(
        self,
        session_id: SessionId,
        text: str,
        *,
        checkpoint_id: CompactionId | None = None,
        turn_ids: tuple[TurnId, ...] | None = None,
        owner: DynOwner | str | None = None,
        status: CompactionStatus | str = CompactionStatus.ACTIVE,
        supersedes: CompactionId | str | None = None,
        sealed: bool = True,
    ) -> CompactionCheckpoint:
        if self._compactions is None:
            raise RoleStoreError("compaction repository is not configured")
        try:
            session = await self._log.session(session_id)
        except UnknownSessionError as error:
            raise SessionNotFoundError(f"session {session_id!r} not found") from error
        records = await self._log.read(session_id)
        tip = await self._line_state.get(session_id)
        current_line = line(turns_from(records, session_id), tip=tip)
        if not current_line:
            raise ValueError("cannot compact an empty session line")
        resolved_owner = DynOwner.SHARED if owner is None else DynOwner.coerce(owner)
        owner_line = tuple(
            turn for turn in current_line if turn.owner.is_shared or turn.owner == resolved_owner
        )
        if not owner_line:
            raise ValueError("cannot compact an empty owner-visible line")
        if turn_ids is None:
            selected_turns = owner_line
        else:
            selected_ids = tuple(turn_ids)
            if not selected_ids:
                raise ValueError("compaction turn_ids must be non-empty")
            prefix_ids = tuple(turn.id for turn in owner_line[: len(selected_ids)])
            if selected_ids != prefix_ids:
                raise ValueError("compaction checkpoint must cover a sealed line prefix")
            selected_turns = owner_line[: len(selected_ids)]
        if not text.strip():
            raise ValueError("compaction text must be non-empty")
        settings = await self._context.get(session_id, session.context_mode)
        selected_ids = tuple(turn.id for turn in selected_turns)
        resolved_status = (
            status if isinstance(status, CompactionStatus) else CompactionStatus(status)
        )
        resolved_supersedes = None if supersedes is None else CompactionId(str(supersedes))
        snapshot_hash = line_hash(selected_turns)
        checkpoint = CompactionCheckpoint(
            id=checkpoint_id if checkpoint_id is not None else new_compaction_id(),
            session_id=session_id,
            turn_ids=selected_ids,
            snapshot=Snapshot(
                line_hash=snapshot_hash,
                context_mode=settings.mode,
                tip=selected_turns[-1].id,
            ),
            text=text,
            created_at=self._clock(),
            owner=resolved_owner,
            tip=selected_turns[-1].id,
            context_mode=settings.mode,
            source_hash=snapshot_hash,
            status=resolved_status,
            supersedes=resolved_supersedes,
            sealed=sealed,
        )
        client_id = new_client_id()
        async with self._lease_keeper(session_id, client_id):
            created = await self._compactions.create(checkpoint)
        return created

    async def compaction_checkpoints(
        self,
        session_id: SessionId,
        *,
        owner: DynOwner | str | None = None,
    ) -> tuple[CompactionCheckpoint, ...]:
        try:
            await self._log.session(session_id)
        except UnknownSessionError as error:
            raise SessionNotFoundError(f"session {session_id!r} not found") from error
        if self._compactions is None:
            return ()
        return await self._compactions.list(session_id, owner=owner)

    async def list_compaction_checkpoints(
        self,
        session_id: SessionId,
        *,
        owner: DynOwner | str | None = None,
    ) -> tuple[CompactionCheckpoint, ...]:
        return await self.compaction_checkpoints(session_id, owner=owner)

    async def get_compaction_checkpoint(
        self,
        session_id: SessionId,
        checkpoint_id: CompactionId,
        *,
        owner: DynOwner | str | None = None,
    ) -> CompactionCheckpoint | None:
        try:
            await self._log.session(session_id)
        except UnknownSessionError as error:
            raise SessionNotFoundError(f"session {session_id!r} not found") from error
        if self._compactions is None:
            return None
        return await self._compactions.get(
            checkpoint_id,
            session_id=session_id,
            owner=owner,
        )

    async def write_summary(
        self,
        session_id: SessionId,
        turn_id: TurnId | None = None,
        text: str | None = None,
        *,
        start_turn: TurnId | None = None,
        end_turn: TurnId | None = None,
        start_turn_id: TurnId | None = None,
        end_turn_id: TurnId | None = None,
        covers_from: int | None = None,
        covers_to: int | None = None,
        status: DynStatus | str = DynStatus.ACTIVE,
        supersedes: DynId | str | None = None,
        owner: DynOwner | str | None = None,
        source: str | None = None,
        usage: TokenUsage | None = None,
    ) -> DynTurn:
        """Записать agent-выжимку турна или range; static-сессия отвергается."""
        if text is None or not text.strip():
            raise ValueError("write_summary requires non-empty text")
        try:
            session = await self._log.session(session_id)
        except UnknownSessionError as error:
            raise SessionNotFoundError(f"session {session_id!r} not found") from error
        if session.context_mode is ContextMode.STATIC:
            raise ValueError("static session has no dynamic layer")
        start_raw = start_turn if start_turn is not None else start_turn_id
        end_raw = end_turn if end_turn is not None else end_turn_id
        if turn_id is not None:
            if start_raw is None:
                start_raw = turn_id
            elif start_raw != turn_id:
                raise ValueError("write_summary turn_id conflicts with start_turn")
            if end_raw is None:
                end_raw = turn_id
        if start_raw is None:
            raise ValueError("write_summary requires turn_id or start_turn/end_turn")
        now = self._clock()
        client_id = new_client_id()
        legacy_only = (
            turn_id is not None
            and start_turn is None
            and end_turn is None
            and start_turn_id is None
            and end_turn_id is None
            and covers_from is None
            and covers_to is None
        )
        async with self._lease_keeper(session_id, client_id):
            if legacy_only:
                dyn = await self._log.write_dyn(
                    session_id,
                    at_turn=turn_id,
                    text=text,
                    client_id=client_id,
                    now=now,
                    status=status,
                    supersedes=supersedes,
                    owner=owner,
                    source=source,
                    usage=usage,
                )
            else:
                dyn = await self._log.write_dyn(
                    session_id,
                    at_turn=turn_id,
                    start_turn=start_raw,
                    end_turn=end_raw,
                    covers_from=covers_from,
                    covers_to=covers_to,
                    text=text,
                    client_id=client_id,
                    now=now,
                    status=status,
                    supersedes=supersedes,
                    owner=owner,
                    source=source,
                    usage=usage,
                )
        return dyn

    async def summaries(
        self,
        session_id: SessionId,
        *,
        owner: DynOwner | str | None = None,
    ) -> tuple[DynTurn, ...]:
        try:
            await self._log.session(session_id)
        except UnknownSessionError as error:
            raise SessionNotFoundError(f"session {session_id!r} not found") from error
        return await self._log.dyn(session_id, owner=owner)

    async def session(self, session_id: SessionId) -> Session:
        try:
            return await self._log.session(session_id)
        except UnknownSessionError as error:
            raise SessionNotFoundError(f"session {session_id!r} not found") from error

    async def line_tip(self, session_id: SessionId) -> TurnId | None:
        return await self._line_state.get(session_id)

    async def set_line_tip(self, session_id: SessionId, tip: TurnId) -> None:
        records = await self._log.read(session_id)
        turns = turns_from(records, session_id)
        if all(turn.id != tip for turn in turns):
            raise KeyError(f"unknown turn: {tip}")
        line(turns, tip=tip)
        await self._line_state.set(session_id, tip)

    async def line(self, session_id: SessionId) -> tuple[Turn, ...]:
        try:
            records = await self._log.read(session_id)
        except UnknownSessionError as error:
            raise SessionNotFoundError(f"session {session_id!r} not found") from error
        tip = await self._line_state.get(session_id)
        return line(turns_from(records, session_id), tip=tip)

    async def steps(
        self,
        session_id: SessionId,
        *,
        turn_id: TurnId | None = None,
    ) -> tuple[Step, ...]:
        try:
            return await self._log.list_steps(session_id, turn_id=turn_id)
        except UnknownSessionError as error:
            raise SessionNotFoundError(f"session {session_id!r} not found") from error

    async def user_inputs(
        self,
        session_id: SessionId,
        *,
        turn_id: TurnId | None = None,
    ) -> tuple[UserInputStep, ...]:
        try:
            return await self._log.list_user_inputs(session_id, turn_id=turn_id)
        except UnknownSessionError as error:
            raise SessionNotFoundError(f"session {session_id!r} not found") from error

    async def append_user_input(
        self,
        session_id: SessionId,
        turn_id: TurnId,
        step: UserInputStep,
        *,
        exchange_id: str | None = None,
    ) -> UserInputStep:
        try:
            await self._log.session(session_id)
        except UnknownSessionError as error:
            raise SessionNotFoundError(f"session {session_id!r} not found") from error
        client_id = new_client_id()
        now = self._clock()
        async with self._lease_keeper(session_id, client_id):
            appended = await self._log.append_user_input(
                session_id,
                turn_id,
                step,
                client_id=client_id,
                now=now,
                exchange_id=exchange_id,
            )
        return appended

    async def history(self, session_id: SessionId) -> tuple[Turn, ...]:
        try:
            records = await self._log.read(session_id)
        except UnknownSessionError as error:
            raise SessionNotFoundError(f"session {session_id!r} not found") from error
        return turns_from(records, session_id)

    async def sessions(self) -> tuple[Session, ...]:
        return await self._log.sessions()


def _role_scopes(role: Entity) -> frozenset[str]:
    values = role.facets.get("tool", ())
    return frozenset(
        value.value
        for value in values
        if isinstance(value, CategoricalValue) and value.value.strip()
    )


def _role_id(session: Session) -> str:
    try:
        address = Address.parse(session.role)
    except ValueError:
        return session.role
    return address.id


__all__ = ["SessionService"]
