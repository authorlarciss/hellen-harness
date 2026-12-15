"""tau/beta: usage как объект модели."""

from __future__ import annotations

from hellen_ledger.psi.contracts.alpha import SessionId, TurnId
from hellen_storage.psi.contracts.delta import StorageResolver

from hellen_harness.beta.public.usage import UsageRepository
from hellen_harness.psi.contracts.alpha import TokenUsage


async def test_usage_records_and_sums_per_session() -> None:
    usage = UsageRepository(StorageResolver().make_memory_storage())
    await usage.ensure_schema()
    session = SessionId("s-1")
    await usage.record(session, TurnId("t-1"), TokenUsage(2, 3, 5))
    await usage.record(session, TurnId("t-2"), TokenUsage(4, 6, 10))
    await usage.record(SessionId("s-2"), TurnId("t-3"), TokenUsage(1, 1, 2))
    assert await usage.total_for_session(session) == 15
    assert await usage.total_for_session(SessionId("s-2")) == 2
