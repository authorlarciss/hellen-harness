"""In-memory оркестрация агентов поверх SessionService.

Первый срез: subagent, long-lived и reviewer без archive persistence,
tool-loader и HTTP. Parent/child сессии изолированы, у каждой свой lease.
"""

from __future__ import annotations

import asyncio
import contextlib
from dataclasses import dataclass, field, replace

from hellen_alphabet.psi.contracts.alpha import Actor, Address
from hellen_axis.psi.contracts.alpha import Entity
from hellen_ledger.psi.contracts.alpha import ContextMode, SessionId

from hellen_harness.beta.public.identity import profile_from_entity
from hellen_harness.beta.public.roles import RoleRepository
from hellen_harness.beta.public.sessions import SessionService
from hellen_harness.psi.contracts.alpha import (
    AgentHandle,
    AgentKind,
    AgentResult,
    AgentStatus,
    PolicyDeniedError,
    ReviewReport,
    ReviewRequest,
    RoleNotFoundError,
    SessionProfile,
)


@dataclass(slots=True)
class _Run:
    handle: AgentHandle
    status: AgentStatus = AgentStatus.STARTING
    result: AgentResult | None = None
    task: asyncio.Task[None] | None = None
    done: asyncio.Event = field(default_factory=asyncio.Event)


class AgentOrchestrator:
    """spawn/start/send/status/wait/stop/review для дочерних агентов.

    Handles и результаты живут в памяти процесса. Долгоживущий агент
    выполняется фоновой asyncio-задачей; его сессия имеет собственный lease
    и не блокирует parent.
    """

    def __init__(self, sessions: SessionService, roles: RoleRepository) -> None:
        self._sessions = sessions
        self._roles = roles
        self._runs: dict[str, _Run] = {}

    async def spawn(
        self,
        parent_session_id: SessionId,
        role_id: str,
        task: str,
        *,
        profile: SessionProfile | None = None,
    ) -> AgentResult:
        """Создать subagent, выполнить задачу и вернуть результат."""
        run = await self._create_run(
            parent_session_id,
            role_id,
            profile,
            AgentKind.SUBAGENT,
        )
        result = await self._send(run, task)
        run.done.set()
        return result

    async def start(
        self,
        parent_session_id: SessionId,
        role_id: str,
        task: str,
        *,
        profile: SessionProfile | None = None,
    ) -> AgentHandle:
        """Создать long-lived агента и быстро вернуть handle."""
        run = await self._create_run(
            parent_session_id,
            role_id,
            profile,
            AgentKind.LONG_LIVED,
        )
        run.task = asyncio.create_task(self._run_background(run, task))
        return run.handle

    async def send(self, handle_id: str, message: str) -> AgentResult:
        """Отправить сообщение long-lived агенту и дождаться ответа."""
        run = self._run(handle_id)
        if run.task is not None and not run.task.done():
            raise RuntimeError(f"agent {handle_id!r} is running")
        if run.status is AgentStatus.STOPPED:
            raise RuntimeError(f"agent {handle_id!r} is stopped")
        run.done = asyncio.Event()
        result = await self._send(run, message)
        run.done.set()
        return result

    def status(self, handle_id: str) -> AgentStatus:
        return self._run(handle_id).status

    async def wait(self, handle_id: str, timeout_s: float = 30.0) -> AgentResult | None:
        """Дождаться завершения с bounded timeout; None при timeout."""
        if timeout_s <= 0:
            raise ValueError("timeout_s must be positive")
        run = self._run(handle_id)
        if not run.done.is_set():
            try:
                await asyncio.wait_for(run.done.wait(), timeout_s)
            except TimeoutError:
                return None
        return run.result

    async def stop(self, handle_id: str) -> AgentStatus:
        """Остановить running long-lived агента; done/failed не меняем."""
        run = self._run(handle_id)
        task = run.task
        if task is None or task.done():
            return run.status
        task.cancel()
        with contextlib.suppress(asyncio.CancelledError):
            await task
        run.status = AgentStatus.STOPPED
        run.result = AgentResult(
            agent_id=run.handle.agent_id,
            session_id=run.handle.session_id,
            status=AgentStatus.STOPPED,
            error="stopped",
        )
        run.done.set()
        return run.status

    async def review(self, request: ReviewRequest) -> ReviewReport:
        """Запросить ревизию у reviewer-агента."""
        lines = [f"Review target:\n{request.target}"]
        if request.checklist:
            lines.append("Checklist:")
            lines.extend(f"- {item}" for item in request.checklist)
        run = await self._create_run(
            request.parent_session_id,
            request.role_id,
            request.profile,
            AgentKind.REVIEWER,
        )
        result = await self._send(run, "\n".join(lines))
        run.done.set()
        return ReviewReport(
            agent_id=result.agent_id,
            session_id=result.session_id,
            status=result.status,
            text=result.text or result.error or "",
        )

    async def _create_run(
        self,
        parent_session_id: SessionId,
        role_id: str,
        profile: SessionProfile | None,
        kind: AgentKind,
    ) -> _Run:
        parent = await self._sessions.session(parent_session_id)
        parent_role = await self._role(_role_id(parent.role))
        child_role = await self._role(role_id)
        parent_profile = profile_from_entity(parent_role)
        child_profile = profile or profile_from_entity(child_role)
        child_profile = _narrow_profile(parent_profile, child_profile)
        session = await self._sessions.create_session(
            role_id,
            cwd=parent.cwd,
            project=parent.project,
            context_mode=ContextMode.DYNAMIC,
            budget=parent.budget,
            actor=Actor.AGENT,
            parent_session=parent.id,
        )
        handle = AgentHandle(
            agent_id=str(session.id),
            session_id=session.id,
            parent_session_id=parent.id,
            role_id=str(child_role.id),
            kind=kind,
            profile=child_profile,
        )
        run = _Run(handle=handle)
        self._runs[handle.agent_id] = run
        return run

    async def _role(self, role_id: str) -> Entity:
        role = await self._roles.get_role(role_id)
        if role is None:
            raise RoleNotFoundError(f"role {role_id!r} not found")
        return role

    def _run(self, handle_id: str) -> _Run:
        run = self._runs.get(handle_id)
        if run is None:
            raise KeyError(f"unknown agent handle: {handle_id}")
        return run

    async def _run_background(self, run: _Run, task: str) -> None:
        try:
            await self._send(run, task)
        except asyncio.CancelledError:
            run.status = AgentStatus.STOPPED
            run.result = AgentResult(
                agent_id=run.handle.agent_id,
                session_id=run.handle.session_id,
                status=AgentStatus.STOPPED,
                error="cancelled",
            )
            raise
        finally:
            run.done.set()

    async def _send(self, run: _Run, text: str) -> AgentResult:
        run.status = AgentStatus.RUNNING
        try:
            chat = await self._sessions.send(run.handle.session_id, text, actor=Actor.AGENT)
        except asyncio.CancelledError:
            raise
        except Exception as error:  # noqa: BLE001 - результат должен быть явным
            run.status = AgentStatus.FAILED
            run.result = AgentResult(
                agent_id=run.handle.agent_id,
                session_id=run.handle.session_id,
                status=AgentStatus.FAILED,
                error=str(error),
            )
            return run.result
        run.status = AgentStatus.DONE
        run.result = AgentResult(
            agent_id=run.handle.agent_id,
            session_id=run.handle.session_id,
            status=AgentStatus.DONE,
            text=chat.agent_turn.text,
            usage=chat.usage,
        )
        return run.result


def _role_id(value: str) -> str:
    try:
        return Address.parse(value).id
    except ValueError:
        return value


def _narrow_profile(parent: SessionProfile, child: SessionProfile) -> SessionProfile:
    """Проверить, что profile ребёнка — подмножество parent."""
    if not set(child.tools).issubset(parent.tools):
        raise PolicyDeniedError("subagent tools exceed parent tools")
    if not set(child.capabilities).issubset(parent.capabilities):
        raise PolicyDeniedError("subagent capabilities exceed parent capabilities")
    context_limit = child.context_limit
    if parent.context_limit is not None:
        if context_limit is None:
            context_limit = parent.context_limit
        elif context_limit > parent.context_limit:
            raise PolicyDeniedError("subagent context_limit exceeds parent")
    workspace_scope = child.workspace_scope
    if parent.workspace_scope is not None:
        if workspace_scope is not None and workspace_scope != parent.workspace_scope:
            raise PolicyDeniedError("subagent workspace exceeds parent")
        workspace_scope = parent.workspace_scope
    return replace(
        child,
        context_limit=context_limit,
        workspace_scope=workspace_scope,
    )


__all__ = ["AgentOrchestrator"]
