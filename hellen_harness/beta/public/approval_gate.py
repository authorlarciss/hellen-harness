"""Approval gate для ToolDispatcher поверх ApprovalRepository."""

from __future__ import annotations

from hellen_harness.beta.public.approvals import ApprovalRepository
from hellen_harness.beta.public.policy import PolicyEngine
from hellen_harness.psi.contracts.alpha import (
    ApprovalRequiredError,
    ApprovalStatus,
    PolicyDeniedError,
    ToolCall,
    ToolContext,
    ToolSpec,
)


class HarnessApprovalGate:
    """Tool approval через существующий ApprovalRepository.

    Первый вызов без approval_id создаёт/переиспользует pending approval и
    поднимает ApprovalRequiredError с его id. Повторный вызов с approved id
    потребляет approval и разрешает выполнение.
    """

    def __init__(
        self,
        approvals: ApprovalRepository,
        policy: PolicyEngine | None = None,
    ) -> None:
        self._approvals = approvals
        # PolicyEngine остаётся источником session-level policy; gate хранит
        # ссылку для будущего tool-policy расширения без изменения Approval DTO.
        self._policy = policy

    async def check(
        self,
        spec: ToolSpec,
        call: ToolCall,
        context: ToolContext,
    ) -> bool:
        role = context.role
        cwd = context.cwd
        if role is None or not role.strip():
            raise ValueError("tool approval requires ToolContext.role")
        if cwd is None or not cwd.strip():
            raise ValueError("tool approval requires ToolContext.cwd")

        if context.approval_id is None:
            pending = await self._approvals.request(
                role=role,
                actor=context.actor,
                cwd=cwd,
                project=context.project,
                context_mode=context.context_mode,
            )
            raise ApprovalRequiredError(
                f"tool {call.name!r} requires approval",
                approval_id=pending.id,
            )

        approval = await self._approvals.get(context.approval_id)
        if approval is None:
            raise ApprovalRequiredError(
                f"approval {context.approval_id!r} not found",
                approval_id=context.approval_id,
            )
        if (
            approval.role != role
            or approval.actor != context.actor
            or approval.cwd != cwd
            or approval.project != context.project
            or approval.context_mode is not context.context_mode
        ):
            raise PolicyDeniedError(f"approval {approval.id!r} does not match tool context")
        if approval.status is ApprovalStatus.DENIED:
            raise PolicyDeniedError(f"approval {approval.id!r} denied")
        if approval.status is ApprovalStatus.APPROVED:
            await self._approvals.consume(approval.id)
            return True
        raise ApprovalRequiredError(
            f"approval {approval.id!r} is {approval.status.value}",
            approval_id=approval.id,
        )


__all__ = ["HarnessApprovalGate"]
