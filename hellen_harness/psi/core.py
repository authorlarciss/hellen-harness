"""Фасад рантайма: роли, политики, сессии и чат."""

from __future__ import annotations

from collections.abc import AsyncIterator, Callable, Mapping, Sequence
from dataclasses import dataclass
from typing import Any, overload

from hellen_alphabet.psi.contracts.alpha import Actor
from hellen_axis.psi.contracts.alpha import Entity
from hellen_storage.psi.contracts.alpha import BlobRef

from hellen_harness.beta.public.approvals import ApprovalRepository
from hellen_harness.beta.public.compactions import CompactionCheckpointRepository
from hellen_harness.beta.public.context_config import ContextConfigRepository
from hellen_harness.beta.public.line_state import LineStateRepository
from hellen_harness.beta.public.models import ModelRegistry
from hellen_harness.beta.public.orchestration import AgentOrchestrator
from hellen_harness.beta.public.policy import PolicyEngine
from hellen_harness.beta.public.range_summaries import RangeSummaryService
from hellen_harness.beta.public.roles import RoleRepository
from hellen_harness.beta.public.sessions import SessionService
from hellen_harness.beta.public.tool_loop import ToolLoop
from hellen_harness.beta.public.tools import ToolRegistry
from hellen_harness.beta.public.usage import UsageRepository
from hellen_harness.psi.contracts.alpha import (
    AgentHandle,
    AgentResult,
    AgentStatus,
    AgentWaitResult,
    Approval,
    Budget,
    ChatResult,
    CompactionCheckpoint,
    CompactionId,
    CompactionStatus,
    ContentBlock,
    ContextMode,
    ContextSettings,
    DynOwner,
    DynSummaryGenerator,
    DynTurn,
    Note,
    NoteAuthor,
    NoteId,
    Participant,
    ParticipantStatus,
    Pin,
    PinAuthor,
    PinId,
    PolicySpec,
    ReviewReport,
    ReviewRequest,
    RoleSpec,
    Session,
    SessionId,
    SessionProfile,
    Step,
    StreamEvent,
    Summary,
    Turn,
    TurnId,
    UserInputStep,
)


@dataclass(frozen=True, slots=True)
class AgentRuntime:
    """Один вход для CLI/HTTP/UI: данные ролей и чат-цикл."""

    roles: RoleRepository
    policy: PolicyEngine
    approvals: ApprovalRepository
    usage: UsageRepository
    context: ContextConfigRepository
    line_state: LineStateRepository
    sessions: SessionService
    range_summary_service: RangeSummaryService
    orchestrator: AgentOrchestrator
    model_registry: ModelRegistry | None = None
    tool_registry: ToolRegistry | None = None
    tool_loop: ToolLoop | None = None
    compactions: CompactionCheckpointRepository | None = None
    dyn_generator: DynSummaryGenerator | Callable[..., Any] | None = None

    async def put_role(self, spec: RoleSpec) -> Entity:
        return await self.roles.put_role(spec)

    async def put_policy(self, spec: PolicySpec) -> Entity:
        return await self.roles.put_policy(spec)

    async def list_roles(self) -> tuple[Entity, ...]:
        return await self.roles.list_roles()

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
        return await self.sessions.create_session(
            role_id,
            cwd=cwd,
            project=project,
            context_mode=context_mode,
            budget=budget,
            actor=actor,
            approval_id=approval_id,
            parent_session=parent_session,
            profile=profile,
        )

    async def context_settings(self, session_id: SessionId) -> ContextSettings:
        session = await self.sessions.session(session_id)
        return await self.context.get(session_id, session.context_mode)

    async def set_context(
        self, session_id: SessionId, settings: ContextSettings
    ) -> ContextSettings:
        return await self.context.set(session_id, settings)

    async def summarize_range(
        self,
        session_id: SessionId,
        turn_ids: tuple[TurnId, ...],
        ratio: float,
        *,
        owner: DynOwner | str | None = None,
    ) -> Summary:
        return await self.range_summary_service.summarize(
            session_id,
            turn_ids,
            ratio,
            owner=owner,
        )

    async def range_summaries(
        self,
        session_id: SessionId,
        *,
        owner: DynOwner | str | None = None,
    ) -> tuple[Summary, ...]:
        return await self.range_summary_service.list(session_id, owner=owner)

    async def line_tip(self, session_id: SessionId) -> TurnId | None:
        return await self.sessions.line_tip(session_id)

    async def set_line_tip(self, session_id: SessionId, tip: TurnId) -> None:
        await self.sessions.set_line_tip(session_id, tip)

    async def total_usage(self, session_id: SessionId) -> int:
        return await self.usage.total_for_session(session_id)

    async def list_approvals(self) -> tuple[Approval, ...]:
        return await self.approvals.list_approvals()

    async def request(
        self,
        *,
        role: str,
        cwd: str | None = None,
        actor: Actor = Actor.USER,
        project: str | None = None,
        context_mode: ContextMode = ContextMode.DYNAMIC,
        tool_name: str | None = None,
        tool_call_id: str | None = None,
        input_hash: str | None = None,
    ) -> Approval:
        return await self.approvals.request(
            role=role,
            actor=actor,
            cwd=cwd,
            project=project,
            context_mode=context_mode,
            tool_name=tool_name,
            tool_call_id=tool_call_id,
            input_hash=input_hash,
        )

    async def approve(
        self,
        approval_id: str,
        *,
        by: str | None = None,
        principal: str | None = None,
    ) -> Approval:
        decided_by = principal if principal is not None else (by if by is not None else "user")
        return await self.approvals.approve(approval_id, by=decided_by)

    async def deny(
        self,
        approval_id: str,
        reason: str = "",
        *,
        by: str | None = None,
        principal: str | None = None,
    ) -> Approval:
        decided_by = principal if principal is not None else (by if by is not None else "user")
        return await self.approvals.deny(approval_id, reason=reason, by=decided_by)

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
        return await self.sessions.send(
            session_id,
            text,
            actor=actor,
            approval_id=approval_id,
            blocks=blocks,
            attachments=attachments,
            participant_id=participant_id,
            target_participant_id=target_participant_id,
            exchange_id=exchange_id,
        )

    async def edit(
        self,
        session_id: SessionId,
        turn_id: TurnId,
        text: str,
        *,
        actor: Actor = Actor.USER,
        approval_id: str | None = None,
    ) -> ChatResult:
        return await self.sessions.edit_user(
            session_id,
            turn_id,
            text,
            actor=actor,
            approval_id=approval_id,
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
        return await self.sessions.regenerate(
            session_id,
            turn_id,
            actor=actor,
            approval_id=approval_id,
            participant_id=participant_id,
            target_participant_id=target_participant_id,
            exchange_id=exchange_id,
        )

    async def stream(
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
        inner = self.sessions.send_stream(
            session_id,
            text,
            actor=actor,
            approval_id=approval_id,
            blocks=blocks,
            attachments=attachments,
            tool_loop=tool_loop,
            participant_id=participant_id,
            target_participant_id=target_participant_id,
            exchange_id=exchange_id,
        )
        try:
            async for event in inner:
                yield event
        finally:
            close = getattr(inner, "aclose", None)
            if callable(close):
                await close()

    async def write_summary(
        self,
        session_id: SessionId,
        turn_id: TurnId | None = None,
        text: str | None = None,
        **kwargs: Any,
    ) -> DynTurn:
        return await self.sessions.write_summary(
            session_id,
            turn_id,
            text,
            **kwargs,
        )

    async def summaries(
        self,
        session_id: SessionId,
        *,
        owner: DynOwner | str | None = None,
    ) -> tuple[DynTurn, ...]:
        return await self.sessions.summaries(session_id, owner=owner)

    async def line(self, session_id: SessionId) -> tuple[Turn, ...]:
        return await self.sessions.line(session_id)

    async def history(self, session_id: SessionId) -> tuple[Turn, ...]:
        return await self.sessions.history(session_id)

    async def steps(
        self,
        session_id: SessionId,
        *,
        turn_id: TurnId | None = None,
    ) -> tuple[Step, ...]:
        return await self.sessions.steps(session_id, turn_id=turn_id)

    async def user_inputs(
        self,
        session_id: SessionId,
        *,
        turn_id: TurnId | None = None,
    ) -> tuple[UserInputStep, ...]:
        return await self.sessions.user_inputs(session_id, turn_id=turn_id)

    async def append_user_input(
        self,
        session_id: SessionId,
        turn_id: TurnId,
        step: UserInputStep,
        *,
        exchange_id: str | None = None,
    ) -> UserInputStep:
        return await self.sessions.append_user_input(
            session_id,
            turn_id,
            step,
            exchange_id=exchange_id,
        )

    async def append_participant(
        self,
        session_id: SessionId,
        participant: Participant,
    ) -> Participant:
        return await self.sessions.append_participant(session_id, participant)

    async def get_participant(
        self,
        session_id: SessionId,
        participant_id: str,
    ) -> Participant | None:
        return await self.sessions.get_participant(session_id, participant_id)

    async def participants(
        self,
        session_id: SessionId,
        *,
        include_implicit_legacy: bool = True,
    ) -> tuple[Participant, ...]:
        return await self.sessions.participants(
            session_id,
            include_implicit_legacy=include_implicit_legacy,
        )

    async def update_participant_status(
        self,
        session_id: SessionId,
        participant_id: str,
        status: ParticipantStatus | str,
    ) -> Participant:
        return await self.sessions.update_participant_status(
            session_id,
            participant_id,
            status,
        )

    async def update_participant(
        self,
        session_id: SessionId,
        participant_id: str,
        status: ParticipantStatus | str | None = None,
        metadata: Mapping[str, Any] | None = None,
    ) -> Participant:
        return await self.sessions.update_participant(
            session_id,
            participant_id,
            status,
            metadata,
        )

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
        return await self.sessions.append_pin(
            session_id,
            pin,
            pin_id=pin_id,
            author=author,
            supersedes=supersedes,
            owner=owner,
        )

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
        return await self.sessions.write_pin(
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
        return await self.sessions.pins(
            session_id,
            owner=owner,
            active_only=active_only,
        )

    async def list_pins(
        self,
        session_id: SessionId,
        *,
        owner: DynOwner | str | None = None,
        active_only: bool = True,
    ) -> tuple[Pin, ...]:
        return await self.sessions.list_pins(
            session_id,
            owner=owner,
            active_only=active_only,
        )

    async def get_pin(self, session_id: SessionId, pin_id: PinId) -> Pin | None:
        return await self.sessions.get_pin(session_id, pin_id)

    async def append_note(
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
        return await self.sessions.append_note(
            session_id,
            note,
            note_id=note_id,
            author=author,
            supersedes=supersedes,
            owner=owner,
            updated_at=updated_at,
        )

    async def write_note(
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
        return await self.sessions.write_note(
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
        return await self.sessions.notes(
            session_id,
            owner=owner,
            active_only=active_only,
        )

    async def list_notes(
        self,
        session_id: SessionId,
        *,
        owner: DynOwner | str | None = None,
        active_only: bool = True,
    ) -> tuple[Note, ...]:
        return await self.sessions.list_notes(
            session_id,
            owner=owner,
            active_only=active_only,
        )

    async def get_note(
        self,
        session_id: SessionId,
        note_id: NoteId,
        *,
        owner: DynOwner | str | None = None,
    ) -> Note | None:
        return await self.sessions.get_note(session_id, note_id, owner=owner)

    async def update_note(
        self,
        session_id: SessionId,
        note_id: NoteId,
        text: str | None = None,
        *,
        owner: DynOwner | str | None = None,
    ) -> Note:
        return await self.sessions.update_note(
            session_id,
            note_id,
            text,
            owner=owner,
        )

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
        return await self.sessions.revise_note(
            session_id,
            note_id,
            text,
            new_id=new_id,
            author=author,
            owner=owner,
        )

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
        return await self.sessions.supersede_note(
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
        return await self.sessions.create_compaction_checkpoint(
            session_id,
            text,
            checkpoint_id=checkpoint_id,
            turn_ids=turn_ids,
            owner=owner,
            status=status,
            supersedes=supersedes,
            sealed=sealed,
        )

    async def compaction_checkpoints(
        self,
        session_id: SessionId,
        *,
        owner: DynOwner | str | None = None,
    ) -> tuple[CompactionCheckpoint, ...]:
        return await self.sessions.compaction_checkpoints(session_id, owner=owner)

    async def list_compaction_checkpoints(
        self,
        session_id: SessionId,
        *,
        owner: DynOwner | str | None = None,
    ) -> tuple[CompactionCheckpoint, ...]:
        return await self.sessions.list_compaction_checkpoints(
            session_id,
            owner=owner,
        )

    async def get_compaction_checkpoint(
        self,
        session_id: SessionId,
        checkpoint_id: CompactionId,
        *,
        owner: DynOwner | str | None = None,
    ) -> CompactionCheckpoint | None:
        return await self.sessions.get_compaction_checkpoint(
            session_id,
            checkpoint_id,
            owner=owner,
        )

    async def list_sessions(self) -> tuple[Session, ...]:
        return await self.sessions.sessions()

    async def spawn_agent(
        self,
        parent_session_id: SessionId,
        role_id: str,
        task: str,
        *,
        profile: SessionProfile | None = None,
    ) -> AgentResult:
        return await self.orchestrator.spawn(
            parent_session_id,
            role_id,
            task,
            profile=profile,
        )

    async def start_agent(
        self,
        parent_session_id: SessionId,
        role_id: str,
        task: str,
        *,
        profile: SessionProfile | None = None,
    ) -> AgentHandle:
        return await self.orchestrator.start(
            parent_session_id,
            role_id,
            task,
            profile=profile,
        )

    async def send_agent(self, handle_id: str, message: str) -> AgentResult:
        return await self.orchestrator.send(handle_id, message)

    def agent_status(self, handle_id: str) -> AgentStatus:
        return self.orchestrator.status(handle_id)

    @overload
    async def wait_agent(
        self,
        handle_id: str,
        timeout_s: float = 30.0,
        wake_event: None = None,
        input_event: None = None,
    ) -> AgentResult | None: ...

    @overload
    async def wait_agent(
        self,
        handle_id: str,
        timeout_s: float = 30.0,
        wake_event: object = None,
        input_event: object = None,
    ) -> AgentWaitResult: ...

    async def wait_agent(
        self,
        handle_id: str,
        timeout_s: float = 30.0,
        wake_event: Any | None = None,
        input_event: Any | None = None,
    ) -> AgentResult | AgentWaitResult | None:
        if wake_event is not None or input_event is not None:
            return await self.orchestrator.wait_interruptible(
                handle_id,
                timeout_s,
                wake_event,
                input_event,
            )
        return await self.orchestrator.wait(handle_id, timeout_s=timeout_s)

    async def wait_interruptible(
        self,
        handle_id: str,
        timeout_s: float = 30.0,
        wake_event: Any | None = None,
        input_event: Any | None = None,
    ) -> AgentWaitResult:
        return await self.orchestrator.wait_interruptible(
            handle_id,
            timeout_s,
            wake_event,
            input_event,
        )

    async def wait_agent_interruptible(
        self,
        handle_id: str,
        timeout_s: float = 30.0,
        wake_event: Any | None = None,
        input_event: Any | None = None,
    ) -> AgentWaitResult:
        return await self.wait_interruptible(
            handle_id,
            timeout_s,
            wake_event,
            input_event,
        )

    async def stop_agent(self, handle_id: str) -> AgentStatus:
        return await self.orchestrator.stop(handle_id)

    async def review_agent(self, request: ReviewRequest) -> ReviewReport:
        return await self.orchestrator.review(request)


__all__ = ["AgentRuntime"]
