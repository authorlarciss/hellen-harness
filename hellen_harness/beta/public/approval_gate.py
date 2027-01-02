"""Approval gate для ToolDispatcher поверх ApprovalRepository."""

from __future__ import annotations

from hellen_harness.beta.public.approvals import ApprovalRepository
from hellen_harness.beta.public.grants import (
    ApprovalDenyCache,
    EscalationPolicy,
    EscalationTracker,
    ToolGrantStore,
)
from hellen_harness.beta.public.policy import PolicyEngine
from hellen_harness.psi.contracts.alpha import (
    Approval,
    ApprovalRequiredError,
    ApprovalStatus,
    GrantScope,
    PolicyDeniedError,
    ToolCall,
    ToolContext,
    ToolGrant,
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
        *,
        grant_store: ToolGrantStore | None = None,
        deny_cache: ApprovalDenyCache | None = None,
        escalation_policy: EscalationPolicy | None = None,
        escalation_tracker: EscalationTracker | None = None,
        max_escalations_per_call_turn: int | None = None,
        max_escalations_per_session: int | None = None,
    ) -> None:
        if escalation_tracker is not None and escalation_policy is not None:
            raise ValueError("pass escalation_tracker or escalation_policy, not both")
        if escalation_tracker is None and (
            escalation_policy is not None
            or max_escalations_per_call_turn is not None
            or max_escalations_per_session is not None
        ):
            resolved_escalation_policy = escalation_policy or EscalationPolicy()
            if max_escalations_per_call_turn is not None or max_escalations_per_session is not None:
                resolved_escalation_policy = EscalationPolicy(
                    max_per_call_turn=(
                        max_escalations_per_call_turn
                        if max_escalations_per_call_turn is not None
                        else resolved_escalation_policy.max_per_call_turn
                    ),
                    max_per_session=(
                        max_escalations_per_session
                        if max_escalations_per_session is not None
                        else resolved_escalation_policy.max_per_session
                    ),
                )
            escalation_tracker = EscalationTracker(resolved_escalation_policy)
        self._approvals = approvals
        # PolicyEngine остаётся источником session-level policy; gate хранит
        # ссылку для будущего tool-policy расширения без изменения Approval DTO.
        self._policy = policy
        self._grant_store = grant_store
        self._deny_cache = deny_cache or ApprovalDenyCache()
        self._escalation_tracker = escalation_tracker
        self._seen_denied: set[str] = set()

    @property
    def grant_store(self) -> ToolGrantStore | None:
        return self._grant_store

    @property
    def deny_cache(self) -> ApprovalDenyCache:
        return self._deny_cache

    @property
    def escalation_tracker(self) -> EscalationTracker | None:
        return self._escalation_tracker

    def issue_grant(
        self,
        spec: ToolSpec,
        call: ToolCall,
        context: ToolContext,
        *,
        scope: GrantScope | str = GrantScope.TURN,
        resource: str | None = None,
        expires_at: object | None = None,
        ttl_s: float | None = None,
        issued_by: str = "user",
    ) -> ToolGrant:
        if self._grant_store is None:
            raise ValueError("approval gate has no grant_store configured")
        from datetime import datetime as _datetime

        expires = expires_at if isinstance(expires_at, _datetime) else None
        if expires_at is not None and expires is None:
            raise ValueError("expires_at must be datetime or None")
        return self._grant_store.issue_for(
            spec,
            call,
            context,
            scope=scope,
            resource=resource,
            expires_at=expires,
            ttl_s=ttl_s,
            issued_by=issued_by,
        )

    def revoke_grant(self, grant_id: str, *, reason: str = "", by: str = "user") -> ToolGrant:
        if self._grant_store is None:
            raise ValueError("approval gate has no grant_store configured")
        return self._grant_store.revoke(grant_id, reason=reason, by=by)

    async def deny(
        self,
        approval_id: str,
        *,
        call: ToolCall,
        context: ToolContext,
        reason: str = "",
        by: str = "user",
    ) -> Approval:
        approval = await self._approvals.deny(approval_id, by=by, reason=reason)
        self._seen_denied.add(approval.id)
        self._deny_cache.record(
            call.name,
            call.input_hash,
            context,
            reason=reason or "denied",
        )
        return approval

    async def _check_recent_denial(
        self,
        *,
        spec: ToolSpec,
        call: ToolCall,
        context: ToolContext,
        role: str,
        cwd: str | None,
    ) -> None:
        del spec
        approvals = await self._approvals.list_approvals()
        for approval in reversed(approvals):
            if approval.status is not ApprovalStatus.DENIED:
                continue
            if (
                approval.role != role
                or approval.actor != context.actor
                or approval.cwd != cwd
                or approval.project != context.project
                or approval.context_mode is not context.context_mode
                or approval.tool_name != call.name
                or approval.input_hash != call.input_hash
            ):
                continue
            if approval.id in self._seen_denied:
                continue
            self._seen_denied.add(approval.id)
            self._deny_cache.record(
                call.name,
                call.input_hash,
                context,
                reason=approval.reason or "denied",
            )
            raise PolicyDeniedError(
                f"tool {call.name!r} was denied in current turn "
                f"(deny-cache{': ' + approval.reason if approval.reason else ''})"
            )

    async def check(
        self,
        spec: ToolSpec,
        call: ToolCall,
        context: ToolContext,
    ) -> bool:
        if self._grant_store is not None:
            grant = self._grant_store.find_active(spec, call, context)
            if grant is not None:
                self._grant_store.record_use(grant, context)
                return True
        role = context.role
        cwd = context.cwd
        if role is None or not role.strip():
            raise ValueError("tool approval requires ToolContext.role")
        if cwd is not None and not cwd.strip():
            raise ValueError("tool approval requires non-empty ToolContext.cwd or None")

        tool_name = spec.name
        tool_call_id = call.id
        input_hash = call.input_hash
        if context.approval_id is None:
            if self._deny_cache.is_denied(tool_name, input_hash, context):
                cached_reason = self._deny_cache.reason(tool_name, input_hash, context)
                raise PolicyDeniedError(
                    f"tool {call.name!r} was denied in current turn "
                    f"(deny-cache{': ' + cached_reason if cached_reason else ''})"
                )
            await self._check_recent_denial(
                spec=spec,
                call=call,
                context=context,
                role=role,
                cwd=cwd,
            )
            pending = await self._approvals.request(
                role=role,
                actor=context.actor,
                cwd=cwd,
                project=context.project,
                context_mode=context.context_mode,
                tool_name=tool_name,
                tool_call_id=tool_call_id,
                input_hash=input_hash,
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
        # Backward compat: legacy context-only approval has no tool metadata.
        if (approval.tool_name, approval.tool_call_id, approval.input_hash) != (
            None,
            None,
            None,
        ) and (
            approval.tool_name != tool_name
            or approval.tool_call_id != tool_call_id
            or approval.input_hash != input_hash
        ):
            raise PolicyDeniedError(
                f"approval {approval.id!r} does not match tool call {tool_call_id!r}"
            )
        if approval.status is ApprovalStatus.DENIED:
            self._seen_denied.add(approval.id)
            self._deny_cache.record(
                tool_name,
                input_hash,
                context,
                reason=approval.reason or "denied",
            )
            raise PolicyDeniedError(f"approval {approval.id!r} denied")
        if approval.status is ApprovalStatus.APPROVED:
            await self._approvals.consume(approval.id)
            return True
        raise ApprovalRequiredError(
            f"approval {approval.id!r} is {approval.status.value}",
            approval_id=approval.id,
        )


__all__ = ["HarnessApprovalGate"]
