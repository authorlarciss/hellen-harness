"""tau/beta: durable-настройки контекста."""

from __future__ import annotations

from hellen_ledger.psi.contracts.alpha import ContextMode, SessionId
from hellen_storage.psi.contracts.delta import StorageResolver

from hellen_harness.beta.public.context_config import ContextConfigRepository
from hellen_harness.psi.contracts.alpha import ContextSettings


async def test_context_settings_roundtrip() -> None:
    repo = ContextConfigRepository(StorageResolver().make_memory_storage())
    await repo.ensure_schema()
    session = SessionId("s-1")
    default = await repo.get(session, ContextMode.DYNAMIC)
    assert default.mode is ContextMode.DYNAMIC
    assert default.raw_tail == 6

    saved = await repo.set(session, ContextSettings(mode=ContextMode.STATIC, raw_tail=2))
    assert saved.mode is ContextMode.STATIC
    loaded = await repo.get(session, ContextMode.DYNAMIC)
    assert loaded.mode is ContextMode.STATIC
    assert loaded.raw_tail == 2
