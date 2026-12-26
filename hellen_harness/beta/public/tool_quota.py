"""In-memory sliding-window rate quotas и concurrency limiter для tools."""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass, field
from datetime import UTC, datetime

from hellen_alphabet.psi.contracts.alpha import Actor

from hellen_harness.psi.contracts.alpha import ToolContext, ToolSpec


@dataclass(slots=True)
class ToolQuotaLease:
    """Lease активной concurrency-квоты."""

    tool_name: str
    session_key: str
    actor_key: str
    active_keys: tuple[tuple[str, str], ...] = field(default_factory=tuple)
    released: bool = False


@dataclass(frozen=True, slots=True)
class ToolQuotaDecision:
    """Результат acquire: allowed или denial с error_code."""

    allowed: bool
    error_code: str | None = None
    reason: str = ""
    lease: ToolQuotaLease | None = None


def _choose_int(name: str, *values: int | None) -> int | None:
    chosen: int | None = None
    for value in values:
        if value is None:
            continue
        if chosen is not None and chosen != value:
            raise ValueError(f"conflicting values for {name}")
        chosen = value
    if chosen is not None and (
        isinstance(chosen, bool) or not isinstance(chosen, int) or chosen < 1
    ):
        raise ValueError(f"{name} must be a positive integer or None")
    return chosen


class ToolQuotaPolicy:
    """Sliding-window limits + in-memory concurrency lease limiter.

    Fixed semantics:
    - window is **sliding** (timestamps expire individually after window_s);
    - per-tool window exceeded -> error_code='rate_limited';
    - per-session/per-actor/per-tool-session/per-tool-actor -> 'quota_exceeded';
    - max concurrent tool/session -> 'tool_busy';
    - denied results use status=OK (handler did not run, no side effects).
    """

    def __init__(
        self,
        *,
        window_s: float | None = None,
        window: float | None = None,
        window_seconds: float | None = None,
        per_tool: int | None = None,
        per_session: int | None = None,
        per_actor: int | None = None,
        per_tool_session: int | None = None,
        per_tool_actor: int | None = None,
        per_tool_limit: int | None = None,
        per_session_limit: int | None = None,
        per_actor_limit: int | None = None,
        max_concurrent_tool: int | None = None,
        max_concurrent_session: int | None = None,
        max_concurrent: int | None = None,
        max_concurrent_per_tool: int | None = None,
        max_concurrent_per_session: int | None = None,
        clock: Callable[[], datetime] | None = None,
    ) -> None:
        raw_window = window_s if window_s is not None else window
        if raw_window is None:
            raw_window = window_seconds
        if raw_window is None:
            raw_window = 60.0
        if (
            isinstance(raw_window, bool)
            or not isinstance(raw_window, (int, float))
            or raw_window <= 0
        ):
            raise ValueError("window_s must be positive")
        self._window_s = float(raw_window)
        self._per_tool = _choose_int("per_tool", per_tool, per_tool_limit)
        self._per_session = _choose_int("per_session", per_session, per_session_limit)
        self._per_actor = _choose_int("per_actor", per_actor, per_actor_limit)
        self._per_tool_session = _choose_int("per_tool_session", per_tool_session)
        self._per_tool_actor = _choose_int("per_tool_actor", per_tool_actor)
        self._max_concurrent_tool = _choose_int(
            "max_concurrent_tool",
            max_concurrent_tool,
            max_concurrent,
            max_concurrent_per_tool,
        )
        self._max_concurrent_session = _choose_int(
            "max_concurrent_session",
            max_concurrent_session,
            max_concurrent_per_session,
        )
        self._clock = clock or (lambda: datetime.now(UTC))
        self._window_calls: dict[tuple[str, str], list[float]] = {}
        self._active: dict[tuple[str, str], int] = {}

    @property
    def window_s(self) -> float:
        return self._window_s

    @property
    def enabled(self) -> bool:
        return any(
            value is not None
            for value in (
                self._per_tool,
                self._per_session,
                self._per_actor,
                self._per_tool_session,
                self._per_tool_actor,
                self._max_concurrent_tool,
                self._max_concurrent_session,
            )
        )

    def _now_ts(self) -> float:
        now = self._clock()
        if now.tzinfo is None or now.utcoffset() is None:
            now = now.replace(tzinfo=UTC)
        return now.timestamp()

    def _prune(self, key: tuple[str, str], now: float) -> list[float]:
        cutoff = now - self._window_s
        values = [ts for ts in self._window_calls.get(key, ()) if ts > cutoff]
        if values:
            self._window_calls[key] = values
        else:
            self._window_calls.pop(key, None)
        return values

    def _deny(self, error_code: str, detail: str) -> ToolQuotaDecision:
        return ToolQuotaDecision(
            allowed=False,
            error_code=error_code,
            reason=f"{error_code}: {detail}",
        )

    def acquire(
        self,
        tool: ToolSpec | str,
        context: ToolContext | None = None,
        *,
        call: object | None = None,
    ) -> ToolQuotaDecision:
        del call
        tool_name = tool.name if isinstance(tool, ToolSpec) else str(tool)
        ctx = context or ToolContext()
        session_key = str(ctx.session_id) if ctx.session_id is not None else "<none>"
        actor_key = ctx.actor.value if isinstance(ctx.actor, Actor) else str(ctx.actor)
        now = self._now_ts()
        tool_key = ("tool", tool_name)
        session_window_key = ("session", session_key)
        actor_window_key = ("actor", actor_key)
        tool_session_key = ("tool_session", f"{tool_name}\x00{session_key}")
        tool_actor_key = ("tool_actor", f"{tool_name}\x00{actor_key}")

        # Concurrency check first: an in-flight call should surface tool_busy.
        if self._max_concurrent_tool is not None:
            active = self._active.get(tool_key, 0)
            if active >= self._max_concurrent_tool:
                return self._deny(
                    "tool_busy",
                    f"tool {tool_name!r} already has {active} concurrent calls",
                )
        if self._max_concurrent_session is not None:
            session_active_key = ("session", session_key)
            active = self._active.get(session_active_key, 0)
            if active >= self._max_concurrent_session:
                return self._deny(
                    "tool_busy",
                    f"session {session_key!r} already has {active} concurrent calls",
                )

        window_specs: list[tuple[tuple[str, str], int, str, str]] = []
        if self._per_tool is not None:
            window_specs.append((tool_key, self._per_tool, "rate_limited", "per-tool"))
        if self._per_session is not None:
            window_specs.append(
                (session_window_key, self._per_session, "quota_exceeded", "per-session")
            )
        if self._per_actor is not None:
            window_specs.append((actor_window_key, self._per_actor, "quota_exceeded", "per-actor"))
        if self._per_tool_session is not None:
            window_specs.append(
                (
                    tool_session_key,
                    self._per_tool_session,
                    "quota_exceeded",
                    "per-tool-session",
                )
            )
        if self._per_tool_actor is not None:
            window_specs.append(
                (
                    tool_actor_key,
                    self._per_tool_actor,
                    "quota_exceeded",
                    "per-tool-actor",
                )
            )
        for key, limit, error_code, label in window_specs:
            existing = self._prune(key, now)
            if len(existing) >= limit:
                return self._deny(
                    error_code,
                    f"{label} limit {limit}/{self._window_s:g}s exceeded",
                )

        for key, _limit, _error_code, _label in window_specs:
            self._window_calls.setdefault(key, []).append(now)

        active_keys: list[tuple[str, str]] = []
        if self._max_concurrent_tool is not None:
            self._active[tool_key] = self._active.get(tool_key, 0) + 1
            active_keys.append(tool_key)
        if self._max_concurrent_session is not None:
            session_active_key = ("session", session_key)
            self._active[session_active_key] = self._active.get(session_active_key, 0) + 1
            active_keys.append(session_active_key)
        return ToolQuotaDecision(
            allowed=True,
            reason="allowed",
            lease=ToolQuotaLease(
                tool_name=tool_name,
                session_key=session_key,
                actor_key=actor_key,
                active_keys=tuple(active_keys),
            ),
        )

    def release(self, lease: ToolQuotaLease | None) -> None:
        if lease is None or lease.released:
            return
        lease.released = True
        for key in lease.active_keys:
            active = self._active.get(key, 0) - 1
            if active > 0:
                self._active[key] = active
            else:
                self._active.pop(key, None)

    def active_count(self, *, tool: str | None = None, session: object | None = None) -> int:
        if tool is not None:
            return self._active.get(("tool", tool), 0)
        if session is not None:
            return self._active.get(("session", str(session)), 0)
        return sum(self._active.values())

    def window_count(self, *, tool: str | None = None, session: object | None = None) -> int:
        now = self._now_ts()
        if tool is not None:
            return len(self._prune(("tool", tool), now))
        if session is not None:
            return len(self._prune(("session", str(session)), now))
        return sum(len(self._prune(key, now)) for key in list(self._window_calls))


__all__ = ["ToolQuotaDecision", "ToolQuotaLease", "ToolQuotaPolicy"]
