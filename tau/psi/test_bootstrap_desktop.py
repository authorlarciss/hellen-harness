"""tau/psi: optional build_runtime desktop_backend registration."""

from __future__ import annotations

from collections.abc import Sequence
from pathlib import Path
from typing import Any

from hellen_storage.psi.contracts.delta import MemoryBlobStore

from hellen_harness.psi.bootstrap import build_runtime
from hellen_harness.psi.contracts.alpha import ToolCall, ToolContext


class FakeDesktopBackend:
    def __init__(self) -> None:
        self.calls: list[tuple[Any, ...]] = []

    async def ensure_available(self) -> None:
        self.calls.append(("ensure_available",))

    async def list_windows(self, session_id: str) -> list[dict[str, Any]]:
        self.calls.append(("list_windows", session_id))
        return [{"id": "win-1", "title": "Bootstrap Desktop"}]

    async def screenshot(
        self,
        session_id: str,
        *,
        screen: str | None = None,
        window_id: str | None = None,
    ) -> bytes:
        self.calls.append(("screenshot", session_id, screen, window_id))
        return b"\x89PNG\r\n\x1a\n"

    async def click(
        self,
        session_id: str,
        x: int,
        y: int,
        *,
        button: str = "left",
        screen: str | None = None,
        window_id: str | None = None,
    ) -> dict[str, Any]:
        del session_id, x, y, button, screen, window_id
        return {"clicked": True}

    async def type_text(
        self,
        session_id: str,
        *,
        text: str,
        screen: str | None = None,
        window_id: str | None = None,
    ) -> dict[str, Any]:
        del session_id, text, screen, window_id
        return {"typed": True}

    async def key(
        self,
        session_id: str,
        *,
        key: str,
        modifiers: Sequence[str] = (),
        screen: str | None = None,
        window_id: str | None = None,
    ) -> dict[str, Any]:
        del session_id, key, modifiers, screen, window_id
        return {"pressed": True}

    async def abort(self, session_id: str) -> None:
        del session_id

    async def close(self) -> None:
        return None


async def test_build_runtime_desktop_backend_registration_and_legacy(
    tmp_path: Path,
) -> None:
    legacy = await build_runtime(
        tmp_path / "legacy-ledger",
        tmp_path / "legacy-model",
    )
    assert legacy.tool_registry is None
    assert legacy.tool_loop is None

    backend = FakeDesktopBackend()
    blob_store = MemoryBlobStore()
    runtime = await build_runtime(
        tmp_path / "ledger",
        tmp_path / "model",
        desktop_backend=backend,
        blob_store=blob_store,
    )
    assert runtime.tool_registry is not None
    assert runtime.tool_loop is not None
    for name in (
        "desktop.list_windows",
        "desktop.screenshot",
        "desktop.click",
        "desktop.type",
        "desktop.key",
    ):
        assert name in runtime.tool_registry
    spec = runtime.tool_registry.get_spec("desktop.list_windows")
    assert spec.metadata["desktop"] is True
    assert spec.metadata["untrusted"] is True
    assert spec.scopes == ("desktop.read",)

    dispatcher = runtime.tool_loop.dispatcher
    result = await dispatcher.execute(
        ToolCall(
            id="desktop-list",
            name="desktop.list_windows",
            arguments={"session_id": "boot-1"},
        ),
        ToolContext(
            scopes=frozenset({"desktop.read"}),
            session_id=None,
            cwd="/work",
        ),
    )
    assert result.ok is True
    assert result.output["session_id"] == "boot-1"
    assert result.output["windows"][0]["id"] == "win-1"
    assert ("list_windows", "boot-1") in backend.calls
