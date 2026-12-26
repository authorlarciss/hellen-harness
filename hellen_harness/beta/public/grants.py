"""In-memory ToolGrant store + deny-cache + escalation limiter (ADR-0009)."""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass
from datetime import UTC, datetime, timedelta
from typing import Any
from uuid import uuid4

from hellen_alphabet.psi.contracts.alpha import Actor

from hellen_harness.psi.contracts.alpha import GrantAuditEvent as GrantAuditEvent
from hellen_harness.psi.contracts.alpha import (
    GrantAuditEventType as GrantAuditEventType,
)
from hellen_harness.psi.contracts.alpha import GrantScope as GrantScope
from hellen_harness.psi.contracts.alpha import ToolCall, ToolContext, ToolRisk, ToolSpec
from hellen_harness.psi.contracts.alpha import ToolGrant as ToolGrant


def _clock() -> datetime:
    return datetime.now(UTC)


def _aware(value: datetime) -> datetime:
    if value.tzinfo is None or value.utcoffset() is None:
        raise ValueError("timestamp must be timezone-aware")
    return value.astimezone(UTC)


def context_session_id(context: ToolContext) -> str | None:
    if context.session_id is not None:
        return str(context.session_id)
    meta = context.metadata or {}
    value = meta.get("session_id")
    return str(value) if value is not None and str(value).strip() else None


def context_turn_id(context: ToolContext) -> str | None:
    for attr in ("turn_id",):
        value = getattr(context, attr, None)
        if value is not None and str(value).strip():
            return str(value)
    meta = context.metadata or {}
    for key in ("turn_id", "user_turn_id"):
        value = meta.get(key)
        if value is not None and str(value).strip():
            return str(value)
    return None


def _context_resource(context: ToolContext) -> str | None:
    meta = context.metadata or {}
    for key in ("resource", "workspace_root"):
        value = meta.get(key)
        if isinstance(value, str) and value.strip():
            return value
    if context.cwd is not None and context.cwd.strip():
        return context.cwd
    return None


class ToolGrantStore:
    """In-memory store грантов; намеренно не переносится между сессиями/runtime.

    Грант разрешён только для ToolRisk.READ и non-destructive tools.
    """

    def __init__(
        self,
        *,
        clock: Callable[[], datetime] = _clock,
        audit_sink: Callable[[GrantAuditEvent], Any] | None = None,
    ) -> None:
        self._clock = clock
        self._audit_sink = audit_sink
        self._grants: dict[str, ToolGrant] = {}
        self._audit: list[GrantAuditEvent] = []
        self._expired_emitted: set[str] = set()

    @property
    def audit(self) -> tuple[GrantAuditEvent, ...]:
        return tuple(self._audit)

    @property
    def events(self) -> tuple[GrantAuditEvent, ...]:
        return self.audit

    @property
    def audit_events(self) -> tuple[GrantAuditEvent, ...]:
        return self.audit

    @property
    def grants(self) -> tuple[ToolGrant, ...]:
        return tuple(self._grants.values())

    def _emit(
        self,
        event_type: GrantAuditEventType,
        grant: ToolGrant,
        *,
        actor: Actor | None = None,
        session_id: str | None = None,
        turn_id: str | None = None,
        reason: str = "",
    ) -> None:
        event = GrantAuditEvent(
            event_type=event_type,
            grant_id=grant.grant_id,
            tool=grant.tool,
            at=self._clock(),
            actor=actor,
            session_id=session_id if session_id is not None else grant.session_id,
            turn_id=turn_id if turn_id is not None else grant.turn_id,
            reason=reason,
            issued_by=grant.issued_by,
        )
        self._audit.append(event)
        if self._audit_sink is not None:
            self._audit_sink(event)

    def issue(
        self,
        tool: str | ToolSpec | None = None,
        *,
        spec: ToolSpec | None = None,
        grant_id: str | None = None,
        scope: GrantScope | str = GrantScope.TURN,
        resource: str | None = None,
        session_id: str | None = None,
        turn_id: str | None = None,
        expires_at: datetime | None = None,
        ttl_s: float | None = None,
        ttl: float | None = None,
        issued_by: str = "user",
        risk: ToolRisk | str | None = None,
        destructive: bool = False,
        actor: Actor | None = None,
    ) -> ToolGrant:
        if spec is None and isinstance(tool, ToolSpec):
            spec = tool
        tool_name: str | None = None
        if isinstance(tool, str):
            tool_name = tool
        elif spec is not None:
            tool_name = spec.name
        if tool_name is None or not tool_name.strip():
            raise ValueError("grant requires tool name or spec")
        resolved_risk = risk
        if spec is not None:
            if resolved_risk is not None and ToolRisk(resolved_risk) is not spec.risk:
                raise ValueError("grant risk does not match tool spec")
            resolved_risk = spec.risk
            if getattr(spec, "destructive", False):
                raise ValueError("grants are only allowed for non-destructive tools")
        if resolved_risk is None:
            resolved_risk = ToolRisk.READ
        if ToolRisk(resolved_risk) is not ToolRisk.READ:
            raise ValueError("grants are only allowed for ToolRisk.READ tools")
        if destructive:
            raise ValueError("grants are only allowed for non-destructive tools")
        grant_scope = scope if isinstance(scope, GrantScope) else GrantScope(scope)
        if ttl_s is not None and ttl is not None:
            raise ValueError("pass ttl_s or ttl, not both")
        raw_ttl = ttl_s if ttl_s is not None else ttl
        if raw_ttl is not None:
            if isinstance(raw_ttl, bool) or not isinstance(raw_ttl, (int, float)) or raw_ttl <= 0:
                raise ValueError("grant ttl must be positive")
            ttl_expires = self._clock() + timedelta(seconds=float(raw_ttl))
            if expires_at is not None:
                raise ValueError("pass expires_at or ttl, not both")
            expires_at = ttl_expires
        if expires_at is not None:
            expires_at = _aware(expires_at)
        grant = ToolGrant(
            grant_id=grant_id or f"grant_{uuid4().hex}",
            tool=tool_name,
            resource=resource,
            scope=grant_scope,
            session_id=session_id,
            turn_id=turn_id,
            expires_at=expires_at,
            issued_at=self._clock(),
            issued_by=issued_by,
        )
        self._grants[grant.grant_id] = grant
        self._emit(GrantAuditEventType.ISSUED, grant, actor=actor, reason="issued")
        return grant

    create = issue
    grant = issue
    approve = issue

    def issue_for(
        self,
        spec: ToolSpec | str,
        call: ToolCall | None,
        context: ToolContext,
        *,
        scope: GrantScope | str = GrantScope.TURN,
        resource: str | None = None,
        expires_at: datetime | None = None,
        ttl_s: float | None = None,
        issued_by: str = "user",
        grant_id: str | None = None,
    ) -> ToolGrant:
        del call
        tool = spec.name if isinstance(spec, ToolSpec) else spec
        return self.issue(
            tool,
            spec=spec if isinstance(spec, ToolSpec) else None,
            grant_id=grant_id,
            scope=scope,
            resource=resource,
            session_id=context_session_id(context),
            turn_id=context_turn_id(context),
            expires_at=expires_at,
            ttl_s=ttl_s,
            issued_by=issued_by,
            actor=context.actor,
        )

    def get(self, grant_id: str) -> ToolGrant | None:
        return self._grants.get(grant_id)

    def list_grants(self, *, session_id: str | None = None) -> tuple[ToolGrant, ...]:
        grants = list(self._grants.values())
        if session_id is not None:
            grants = [item for item in grants if item.session_id == session_id]
        return tuple(grants)

    def revoke(
        self,
        grant_id: str,
        *,
        reason: str = "",
        by: str = "user",
    ) -> ToolGrant:
        grant = self._grants.get(grant_id)
        if grant is None:
            raise KeyError(f"grant {grant_id!r} not found")
        if grant.revoked:
            return grant
        updated = ToolGrant(
            grant_id=grant.grant_id,
            tool=grant.tool,
            resource=grant.resource,
            scope=grant.scope,
            session_id=grant.session_id,
            turn_id=grant.turn_id,
            expires_at=grant.expires_at,
            issued_at=grant.issued_at,
            issued_by=grant.issued_by,
            used_at=grant.used_at,
            used_count=grant.used_count,
            revoked_at=self._clock(),
            revoked_reason=reason or f"revoked by {by}",
        )
        self._grants[grant_id] = updated
        self._emit(
            GrantAuditEventType.REVOKED,
            updated,
            reason=updated.revoked_reason or "",
        )
        return updated

    def record_use(self, grant: ToolGrant | str, context: ToolContext | None = None) -> ToolGrant:
        grant_id = grant.grant_id if isinstance(grant, ToolGrant) else grant
        existing = self._grants.get(grant_id)
        if existing is None:
            raise KeyError(f"grant {grant_id!r} not found")
        now = self._clock()
        updated = ToolGrant(
            grant_id=existing.grant_id,
            tool=existing.tool,
            resource=existing.resource,
            scope=existing.scope,
            session_id=existing.session_id,
            turn_id=existing.turn_id,
            expires_at=existing.expires_at,
            issued_at=existing.issued_at,
            issued_by=existing.issued_by,
            used_at=now,
            used_count=existing.used_count + 1,
            revoked_at=existing.revoked_at,
            revoked_reason=existing.revoked_reason,
        )
        self._grants[grant_id] = updated
        self._emit(
            GrantAuditEventType.USED,
            updated,
            actor=context.actor if context is not None else None,
            session_id=context_session_id(context) if context is not None else None,
            turn_id=context_turn_id(context) if context is not None else None,
            reason="used",
        )
        return updated

    def _matches_context(
        self,
        grant: ToolGrant,
        context: ToolContext,
        *,
        now: datetime,
    ) -> bool:
        if grant.revoked:
            return False
        if grant.is_expired(now):
            if grant.grant_id not in self._expired_emitted:
                self._expired_emitted.add(grant.grant_id)
                self._emit(
                    GrantAuditEventType.EXPIRED,
                    grant,
                    actor=context.actor,
                    session_id=context_session_id(context),
                    turn_id=context_turn_id(context),
                    reason="expired",
                )
            return False
        session_id = context_session_id(context)
        turn_id = context_turn_id(context)
        if grant.session_id is not None and grant.session_id != session_id:
            return False
        if grant.scope is GrantScope.SESSION:
            if grant.session_id is None or session_id is None or grant.session_id != session_id:
                return False
        else:
            if grant.turn_id is None or turn_id is None or grant.turn_id != turn_id:
                return False
            if grant.session_id is not None and grant.session_id != session_id:
                return False
        if grant.resource is not None:
            resource = _context_resource(context)
            if resource is None or resource != grant.resource:
                return False
        return True

    def find_active(
        self,
        spec: ToolSpec,
        call: ToolCall,
        context: ToolContext,
    ) -> ToolGrant | None:
        del call
        if spec.risk is not ToolRisk.READ or getattr(spec, "destructive", False):
            return None
        now = self._clock()
        candidates = [
            grant
            for grant in self._grants.values()
            if (grant.tool == spec.name or grant.tool in spec.scopes)
        ]
        for grant in candidates:
            if self._matches_context(grant, context, now=now):
                return grant
        return None

    match = find_active
    check = find_active
    get_active = find_active

    def is_active(self, grant: ToolGrant, context: ToolContext) -> bool:
        return self._matches_context(grant, context, now=self._clock())


class ApprovalDenyCache:
    """Turn-scoped deny-cache по (tool, input_hash)."""

    def __init__(self) -> None:
        self._entries: dict[tuple[str, str, str | None, str, str], str] = {}

    @staticmethod
    def key(
        tool: str,
        input_hash: str,
        context: ToolContext,
    ) -> tuple[str, str, str | None, str, str]:
        session = context_session_id(context) or "<none>"
        turn = context_turn_id(context) or "<none>"
        return (session, turn, context.project, tool, input_hash)

    def record(
        self,
        tool: str,
        input_hash: str,
        context: ToolContext,
        *,
        reason: str = "",
    ) -> None:
        self._entries[self.key(tool, input_hash, context)] = reason or "denied"

    def is_denied(self, tool: str, input_hash: str, context: ToolContext) -> bool:
        return self.key(tool, input_hash, context) in self._entries

    def reason(self, tool: str, input_hash: str, context: ToolContext) -> str | None:
        return self._entries.get(self.key(tool, input_hash, context))

    def clear(self) -> None:
        self._entries.clear()

    @property
    def entries(self) -> dict[tuple[str, str, str | None, str, str], str]:
        return dict(self._entries)


@dataclass(frozen=True, slots=True)
class EscalationPolicy:
    max_per_call_turn: int = 1
    max_per_session: int = 3

    def __post_init__(self) -> None:
        for name, value in (
            ("max_per_call_turn", self.max_per_call_turn),
            ("max_per_session", self.max_per_session),
        ):
            if isinstance(value, bool) or not isinstance(value, int) or value < 0:
                raise ValueError(f"escalation {name} must be a non-negative integer")


@dataclass(frozen=True, slots=True)
class EscalationDecision:
    allowed: bool
    error_code: str | None = None
    reason: str = ""


class EscalationTracker:
    """Per-call/turn (default 1) и per-session (default 3) cap попыток."""

    def __init__(self, policy: EscalationPolicy | None = None) -> None:
        self._policy = policy or EscalationPolicy()
        self._call_attempts: dict[tuple[str, str, str], int] = {}
        self._session_attempts: dict[str, int] = {}

    @property
    def policy(self) -> EscalationPolicy:
        return self._policy

    @staticmethod
    def _session_key(context: ToolContext) -> str:
        return context_session_id(context) or "<none>"

    @staticmethod
    def _call_key(call: ToolCall, context: ToolContext) -> tuple[str, str, str]:
        session = context_session_id(context) or "<none>"
        turn = context_turn_id(context) or "<none>"
        tool = call.name
        return (session, turn, f"{tool}:{call.id}")

    def acquire(
        self,
        call: ToolCall,
        context: ToolContext,
        *,
        approval_retry: bool = False,
    ) -> EscalationDecision:
        call_key = self._call_key(call, context)
        if approval_retry and call_key in self._call_attempts:
            return EscalationDecision(allowed=True, reason="approval retry")
        if self._call_attempts.get(call_key, 0) >= self._policy.max_per_call_turn:
            return EscalationDecision(
                allowed=False,
                error_code="escalation_limit",
                reason=(
                    f"escalation_limit: max {self._policy.max_per_call_turn} "
                    "attempt(s) per call/turn exceeded"
                ),
            )
        session_key = self._session_key(context)
        if self._session_attempts.get(session_key, 0) >= self._policy.max_per_session:
            return EscalationDecision(
                allowed=False,
                error_code="escalation_limit",
                reason=(
                    f"escalation_limit: max {self._policy.max_per_session} "
                    "attempt(s) per session exceeded"
                ),
            )
        self._call_attempts[call_key] = self._call_attempts.get(call_key, 0) + 1
        self._session_attempts[session_key] = self._session_attempts.get(session_key, 0) + 1
        return EscalationDecision(allowed=True, reason="allowed")

    def call_attempts(self, call: ToolCall, context: ToolContext) -> int:
        return self._call_attempts.get(self._call_key(call, context), 0)

    def session_attempts(self, context: ToolContext) -> int:
        return self._session_attempts.get(self._session_key(context), 0)

    check = acquire
    allow = acquire
    try_acquire = acquire

    def reset_session(self, context: ToolContext) -> None:
        self._session_attempts.pop(self._session_key(context), None)


__all__ = [
    "ApprovalDenyCache",
    "GrantAuditEvent",
    "GrantAuditEventType",
    "GrantScope",
    "EscalationDecision",
    "EscalationPolicy",
    "EscalationTracker",
    "ToolGrant",
    "ToolGrantStore",
    "context_session_id",
    "context_turn_id",
]
