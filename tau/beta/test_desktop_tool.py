"""tau/beta: first desktop.* slice (DesktopTool + fake backend + blob store)."""

from __future__ import annotations

import asyncio
import json
from collections.abc import Sequence
from typing import Any

import pytest
from hellen_alphabet.psi.contracts.alpha import Actor
from hellen_storage.psi.contracts.delta import MemoryBlobStore

from hellen_harness.beta.public.desktop import (
    DesktopBackend,
    DesktopPolicyError,
    DesktopTool,
    DesktopUnavailableError,
    UnavailableDesktopBackend,
)
from hellen_harness.psi.contracts.alpha import (
    ApprovalRequiredError,
    PolicyDeniedError,
    SessionId,
    ToolCall,
    ToolContext,
    ToolResultStatus,
    ToolRisk,
    ToolSpec,
)
from hellen_harness.psi.contracts.beta import ToolDispatcher, ToolRegistry

PNG = b"\x89PNG\r\n\x1a\n" + b"\x01\x02\x03\x04"


class AllowGate:
    def check(self, spec: ToolSpec, call: ToolCall, context: ToolContext) -> bool:
        return True


class FakeDesktopBackend:
    def __init__(self) -> None:
        self.windows = [
            {"id": "win-1", "title": "Editor", "app": "editor"},
            {"id": "win-2", "title": "Secret", "app": "vault"},
        ]
        self.calls: list[tuple[Any, ...]] = []
        self.aborted: list[str] = []
        self.closed = False
        self.available = True
        self.delay = 0.0
        self.screenshot_data = PNG
        self.allowed_windows: tuple[str, ...] | None = None
        self.allowed_screens: tuple[str, ...] | None = None

    async def ensure_available(self) -> None:
        self.calls.append(("ensure_available",))
        if not self.available:
            raise DesktopUnavailableError("fake desktop unavailable")

    async def list_windows(self, session_id: str) -> list[dict[str, Any]]:
        self.calls.append(("list_windows", session_id))
        if self.delay:
            await asyncio.sleep(self.delay)
        return [dict(item) for item in self.windows]

    async def screenshot(
        self,
        session_id: str,
        *,
        screen: str | None = None,
        window_id: str | None = None,
    ) -> bytes:
        self.calls.append(("screenshot", session_id, screen, window_id))
        if self.delay:
            await asyncio.sleep(self.delay)
        return self.screenshot_data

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
        self.calls.append(("click", session_id, x, y, button, screen, window_id))
        if self.delay:
            await asyncio.sleep(self.delay)
        return {"clicked": [x, y], "button": button}

    async def type_text(
        self,
        session_id: str,
        *,
        text: str,
        screen: str | None = None,
        window_id: str | None = None,
    ) -> dict[str, Any]:
        self.calls.append(("type_text", session_id, text, screen, window_id))
        if self.delay:
            await asyncio.sleep(self.delay)
        return {"typed_text": text}

    async def key(
        self,
        session_id: str,
        *,
        key: str,
        modifiers: Sequence[str] = (),
        screen: str | None = None,
        window_id: str | None = None,
    ) -> dict[str, Any]:
        self.calls.append(("key", session_id, key, modifiers, screen, window_id))
        if self.delay:
            await asyncio.sleep(self.delay)
        return {"key": key, "modifiers": list(modifiers)}

    async def abort(self, session_id: str) -> None:
        self.aborted.append(session_id)

    async def close(self) -> None:
        self.closed = True


def _ctx(
    *,
    actor: Actor = Actor.USER,
    session: str = "s1",
    scopes: set[str] | None = None,
    metadata: dict[str, Any] | None = None,
) -> ToolContext:
    return ToolContext(
        actor=actor,
        scopes=frozenset(scopes or {"desktop.read", "desktop.input"}),
        session_id=SessionId(session),
        cwd="/work",
        metadata=metadata or {},
    )


def _dispatcher(tool: DesktopTool, *, gate: Any = None) -> ToolDispatcher:
    return ToolDispatcher(
        ToolRegistry(builtins=[tool]),
        approval_gate=gate,
    )


async def _call(
    dispatcher: ToolDispatcher,
    name: str,
    arguments: dict[str, Any],
    ctx: ToolContext,
    *,
    call_id: str = "d1",
) -> Any:
    return await dispatcher.execute(
        ToolCall(id=call_id, name=name, arguments=arguments),
        ctx,
    )


def test_desktop_tool_specs_risks_scopes_approval_and_metadata() -> None:
    specs = {spec.name: spec for spec in DesktopTool.manifest.specs}
    assert set(specs) == {
        "desktop.list_windows",
        "desktop.screenshot",
        "desktop.click",
        "desktop.type",
        "desktop.key",
    }
    assert specs["desktop.list_windows"].risk is ToolRisk.READ
    assert specs["desktop.screenshot"].risk is ToolRisk.READ
    assert specs["desktop.list_windows"].requires_approval is False
    # Screenshot is conservative: capture can expose sensitive desktop data.
    assert specs["desktop.screenshot"].requires_approval is True
    assert specs["desktop.list_windows"].scopes == ("desktop.read",)
    assert specs["desktop.screenshot"].scopes == ("desktop.read",)
    for name in ("desktop.click", "desktop.type", "desktop.key"):
        assert specs[name].risk is ToolRisk.EXECUTE
        assert specs[name].requires_approval is True
        assert specs[name].scopes == ("desktop.input",)
    for spec in specs.values():
        assert spec.metadata["desktop"] is True
        assert spec.metadata["untrusted"] is True
        assert spec.metadata["trusted"] is False
    assert "x" in specs["desktop.click"].input_schema["required"]
    assert "y" in specs["desktop.click"].input_schema["required"]
    assert "text" in specs["desktop.type"].input_schema["required"]
    assert "key" in specs["desktop.key"].input_schema["required"]
    assert "window_id" in specs["desktop.screenshot"].input_schema["properties"]


async def test_desktop_fake_backend_list_screenshot_blobref_and_inputs() -> None:
    backend = FakeDesktopBackend()
    blob_store = MemoryBlobStore()
    tool = DesktopTool(backend=backend, blob_store=blob_store)
    dispatcher = _dispatcher(tool, gate=AllowGate())
    ctx = _ctx()

    listed = await _call(
        dispatcher,
        "desktop.list_windows",
        {"session_id": "desk-1"},
        ctx,
        call_id="list",
    )
    assert listed.ok is True
    assert listed.output["session_id"] == "desk-1"
    assert listed.output["count"] == 2
    assert [item["id"] for item in listed.output["windows"]] == ["win-1", "win-2"]
    # Window metadata is JSON-safe.
    json.dumps(listed.output)

    shot = await _call(
        dispatcher,
        "desktop.screenshot",
        {"session_id": "desk-1", "screen": "primary"},
        ctx,
        call_id="shot",
    )
    assert shot.ok is True
    assert shot.output["media_type"] == "image/png"
    assert shot.output["blob_ref"]["media_type"] == "image/png"
    sha = shot.output["sha256"]
    assert shot.output["blob_ref"]["sha256"] == sha
    assert shot.output["uri"] == f"blob://{sha}"
    assert shot.output["bytes"] == len(PNG)
    stored = await blob_store.get(sha)
    assert stored == PNG
    assert "base64" not in json.dumps(shot.output)

    clicked = await _call(
        dispatcher,
        "desktop.click",
        {
            "session_id": "desk-1",
            "x": 12,
            "y": 34,
            "button": "right",
            "window_id": "win-1",
        },
        ctx,
        call_id="click",
    )
    assert clicked.ok is True
    assert clicked.output["clicked"] == [12, 34]
    assert clicked.output["target_kind"] == "window"
    assert clicked.output["window_id"] == "win-1"

    typed = await _call(
        dispatcher,
        "desktop.type",
        {"session_id": "desk-1", "text": "hello", "screen": "primary"},
        ctx,
        call_id="type",
    )
    assert typed.ok is True
    assert typed.output["typed"] is True
    assert typed.output["characters"] == 5
    assert typed.output["screen"] == "primary"

    pressed = await _call(
        dispatcher,
        "desktop.key",
        {
            "session_id": "desk-1",
            "key": "c",
            "modifiers": ["ctrl"],
            "window_id": "win-1",
        },
        ctx,
        call_id="key",
    )
    assert pressed.ok is True
    assert pressed.output["pressed"] is True
    assert pressed.output["key"] == "c"
    assert pressed.output["modifiers"] == ["ctrl"]
    call_names = [item[0] for item in backend.calls]
    assert call_names.count("ensure_available") == 5
    assert "list_windows" in call_names
    assert "screenshot" in call_names
    assert "click" in call_names
    assert "type_text" in call_names
    assert "key" in call_names
    assert ("screenshot", "desk-1", "primary", None) in backend.calls
    assert ("click", "desk-1", 12, 34, "right", None, "win-1") in backend.calls
    assert ("type_text", "desk-1", "hello", "primary", None) in backend.calls
    assert ("key", "desk-1", "c", ("ctrl",), None, "win-1") in backend.calls

    # Screenshot without blob_store fails closed without returning pixels.
    no_blob_backend = FakeDesktopBackend()
    no_blob = DesktopTool(backend=no_blob_backend)
    no_blob_dispatcher = _dispatcher(no_blob, gate=AllowGate())
    no_blob_result = await _call(
        no_blob_dispatcher,
        "desktop.screenshot",
        {"session_id": "desk-noblob", "screen": "primary"},
        ctx,
    )
    assert no_blob_result.ok is False
    assert no_blob_result.error_code == "handler_error"
    assert "blob_store" in (no_blob_result.error or "")


async def test_desktop_owner_and_session_isolation() -> None:
    backend = FakeDesktopBackend()
    tool = DesktopTool(backend=backend, blob_store=MemoryBlobStore())
    dispatcher = _dispatcher(tool, gate=AllowGate())
    alice = _ctx(metadata={"desktop_owner": "alice"})
    bob = _ctx(metadata={"desktop_owner": "bob"})
    alice_other_session = _ctx(
        actor=Actor.AGENT,
        session="s2",
        metadata={},
    )

    first = await _call(
        dispatcher,
        "desktop.list_windows",
        {"session_id": "shared"},
        alice,
        call_id="a1",
    )
    assert first.ok is True
    calls_before = len(backend.calls)

    denied = await _call(
        dispatcher,
        "desktop.list_windows",
        {"session_id": "shared"},
        bob,
        call_id="b1",
    )
    assert denied.ok is False
    assert denied.error_code == "permission_denied"
    assert "owner mismatch" in (denied.error or "")
    assert len(backend.calls) == calls_before

    denied_actor = await _call(
        dispatcher,
        "desktop.click",
        {"session_id": "shared", "x": 1, "y": 2},
        alice_other_session,
        call_id="b2",
    )
    assert denied_actor.ok is False
    assert denied_actor.error_code == "permission_denied"
    assert len(backend.calls) == calls_before

    # Auto sessions are separated per owner.
    auto_alice = await _call(
        dispatcher,
        "desktop.list_windows",
        {},
        alice,
        call_id="auto-a",
    )
    auto_bob = await _call(
        dispatcher,
        "desktop.list_windows",
        {},
        bob,
        call_id="auto-b",
    )
    assert auto_alice.ok is True and auto_bob.ok is True
    assert auto_alice.output["session_id"] != auto_bob.output["session_id"]
    assert "shared" in tool.sessions
    await tool.close()
    assert backend.closed is True
    assert tool.sessions == ()


async def test_desktop_window_screen_allowlists_and_consent_hooks() -> None:
    backend = FakeDesktopBackend()
    tool = DesktopTool(
        backend=backend,
        blob_store=MemoryBlobStore(),
        allowed_windows=("win-1",),
        allowed_screens=("primary",),
    )
    dispatcher = _dispatcher(tool, gate=AllowGate())
    ctx = _ctx()

    listed = await _call(
        dispatcher,
        "desktop.list_windows",
        {"session_id": "allow"},
        ctx,
    )
    assert listed.ok is True
    assert listed.output["count"] == 1
    assert listed.output["windows"][0]["id"] == "win-1"

    blocked_window = await _call(
        dispatcher,
        "desktop.screenshot",
        {"session_id": "allow", "window_id": "win-2"},
        ctx,
    )
    assert blocked_window.ok is False
    assert blocked_window.error_code == "permission_denied"
    assert "window" in (blocked_window.error or "")
    allowed_window = await _call(
        dispatcher,
        "desktop.screenshot",
        {"session_id": "allow", "window_id": "win-1"},
        ctx,
    )
    assert allowed_window.ok is True

    blocked_screen = await _call(
        dispatcher,
        "desktop.screenshot",
        {"session_id": "allow", "screen": "secondary"},
        ctx,
    )
    assert blocked_screen.ok is False
    assert blocked_screen.error_code == "permission_denied"
    assert "screen" in (blocked_screen.error or "")
    allowed_screen = await _call(
        dispatcher,
        "desktop.screenshot",
        {"session_id": "allow", "screen": "primary"},
        ctx,
    )
    assert allowed_screen.ok is True

    blocked_click = await _call(
        dispatcher,
        "desktop.click",
        {"session_id": "allow", "x": 1, "y": 2, "window_id": "win-2"},
        ctx,
    )
    assert blocked_click.ok is False
    assert blocked_click.error_code == "permission_denied"

    # Empty allowlist denies all; wildcard allows matching.
    empty_tool = DesktopTool(
        backend=FakeDesktopBackend(),
        blob_store=MemoryBlobStore(),
        allowed_windows=(),
        allowed_screens=(),
    )
    empty_dispatch = _dispatcher(empty_tool, gate=AllowGate())
    empty_list = await _call(empty_dispatch, "desktop.list_windows", {}, ctx)
    assert empty_list.ok is True
    assert empty_list.output["count"] == 0
    empty_shot = await _call(
        empty_dispatch,
        "desktop.screenshot",
        {"session_id": empty_list.output["session_id"]},
        ctx,
    )
    assert empty_shot.ok is False
    assert empty_shot.error_code == "permission_denied"

    wildcard_backend = FakeDesktopBackend()
    wildcard = DesktopTool(
        backend=wildcard_backend,
        blob_store=MemoryBlobStore(),
        allowed_windows=("win-*",),
        allowed_screens=("*",),
    )
    wildcard_dispatch = _dispatcher(wildcard, gate=AllowGate())
    wildcard_shot = await _call(
        wildcard_dispatch,
        "desktop.screenshot",
        {"session_id": "wild", "screen": "secondary"},
        ctx,
    )
    assert wildcard_shot.ok is True

    # Consent hook receives action/arguments/context and fails closed.
    consent_calls: list[tuple[str, Any, Any, str]] = []

    async def consent(
        action: str,
        arguments: dict[str, Any],
        context: ToolContext,
    ) -> bool:
        consent_calls.append((action, dict(arguments), context, action))
        return action != "desktop.click"

    consent_backend = FakeDesktopBackend()
    consent_tool = DesktopTool(
        backend=consent_backend,
        blob_store=MemoryBlobStore(),
        consent_hook=consent,
    )
    consent_dispatch = _dispatcher(consent_tool, gate=AllowGate())
    allowed = await _call(
        consent_dispatch,
        "desktop.screenshot",
        {"session_id": "consent", "screen": "primary"},
        ctx,
    )
    assert allowed.ok is True
    denied = await _call(
        consent_dispatch,
        "desktop.click",
        {"session_id": "consent", "x": 3, "y": 4},
        ctx,
    )
    assert denied.ok is False
    assert denied.error_code == "permission_denied"
    assert "consent" in (denied.error or "")
    assert [item[0] for item in consent_calls] == [
        "desktop.screenshot",
        "desktop.click",
    ]
    click_calls = [item for item in consent_backend.calls if item[0] == "click"]
    assert click_calls == []

    async def broken_consent(action: str, arguments: dict[str, Any], context: ToolContext) -> bool:
        del action, arguments, context
        raise RuntimeError("consent unavailable")

    broken_tool = DesktopTool(
        backend=FakeDesktopBackend(),
        blob_store=MemoryBlobStore(),
        consent_hook=broken_consent,
    )
    broken_result = await _call(
        _dispatcher(broken_tool, gate=AllowGate()),
        "desktop.list_windows",
        {},
        ctx,
    )
    assert broken_result.ok is False
    assert broken_result.error_code == "permission_denied"

    mapping_tool = DesktopTool(
        backend=FakeDesktopBackend(),
        blob_store=MemoryBlobStore(),
        consent_hook=lambda action, arguments, context: {"allowed": True},
    )
    mapping_result = await _call(
        _dispatcher(mapping_tool, gate=AllowGate()),
        "desktop.list_windows",
        {},
        ctx,
    )
    assert mapping_result.ok is True


async def test_desktop_dispatcher_approval_and_scopes() -> None:
    backend = FakeDesktopBackend()
    tool = DesktopTool(backend=backend, blob_store=MemoryBlobStore())
    registry = ToolRegistry(builtins=[tool])

    no_gate = ToolDispatcher(registry)
    listed = await _call(
        no_gate,
        "desktop.list_windows",
        {"session_id": "s"},
        _ctx(scopes={"desktop.read"}),
    )
    assert listed.ok is True
    for action, arguments in (
        ("desktop.click", {"session_id": "s", "x": 1, "y": 2}),
        ("desktop.type", {"session_id": "s", "text": "x"}),
        ("desktop.key", {"session_id": "s", "key": "Enter"}),
        ("desktop.screenshot", {"session_id": "s", "screen": "primary"}),
    ):
        with pytest.raises(ApprovalRequiredError):
            await _call(no_gate, action, arguments, _ctx())

    allow = _dispatcher(tool, gate=AllowGate())
    with pytest.raises(PolicyDeniedError):
        await _call(
            allow,
            "desktop.click",
            {"session_id": "s", "x": 1, "y": 2},
            _ctx(scopes={"desktop.read"}),
        )
    with pytest.raises(PolicyDeniedError):
        await _call(
            allow,
            "desktop.list_windows",
            {"session_id": "s"},
            _ctx(scopes={"desktop.input"}),
        )


async def test_desktop_timeout_abort_unavailable_and_errors() -> None:
    backend = FakeDesktopBackend()
    backend.delay = 0.2
    tool = DesktopTool(
        backend=backend,
        blob_store=MemoryBlobStore(),
        timeout_s=0.05,
    )
    dispatcher = _dispatcher(tool, gate=AllowGate())
    timed_out = await _call(
        dispatcher,
        "desktop.list_windows",
        {"session_id": "slow"},
        _ctx(),
    )
    assert timed_out.ok is False
    assert timed_out.status is ToolResultStatus.UNKNOWN
    assert timed_out.error_code == "timeout"
    assert "timeout" in (timed_out.error or "")
    assert backend.aborted == ["slow"]

    # Per-call timeout argument also aborts.
    backend.aborted.clear()
    explicit_timeout = await _call(
        dispatcher,
        "desktop.click",
        {"session_id": "slow2", "x": 1, "y": 2, "timeout": 0.05},
        _ctx(),
    )
    assert explicit_timeout.ok is False
    assert explicit_timeout.error_code == "timeout"
    assert backend.aborted == ["slow2"]

    # Default backend is UnavailableDesktopBackend and fails closed.
    unavailable = DesktopTool(blob_store=MemoryBlobStore())
    assert isinstance(unavailable.backend, UnavailableDesktopBackend)
    unavailable_dispatcher = _dispatcher(unavailable, gate=AllowGate())
    for action, arguments in (
        ("desktop.list_windows", {}),
        ("desktop.click", {"x": 1, "y": 2}),
        ("desktop.screenshot", {"screen": "primary"}),
    ):
        result = await _call(unavailable_dispatcher, action, arguments, _ctx())
        assert result.ok is False
        assert result.error_code == "desktop_unavailable"

    # Backend reporting unavailable / raising unavailable fails closed.
    backend.available = False
    backend.delay = 0.0
    unavailable_result = await _call(
        dispatcher,
        "desktop.list_windows",
        {"session_id": "down"},
        _ctx(),
    )
    assert unavailable_result.ok is False
    assert unavailable_result.error_code == "desktop_unavailable"

    # Direct UnavailableDesktopBackend methods all raise fail-closed.
    raw_backend = UnavailableDesktopBackend()
    with pytest.raises(DesktopUnavailableError):
        await raw_backend.ensure_available()
    with pytest.raises(DesktopUnavailableError):
        await raw_backend.list_windows("s")
    with pytest.raises(DesktopUnavailableError):
        await raw_backend.screenshot("s")
    with pytest.raises(DesktopUnavailableError):
        await raw_backend.click("s", 1, 2)
    with pytest.raises(DesktopUnavailableError):
        await raw_backend.type_text("s", text="x")
    with pytest.raises(DesktopUnavailableError):
        await raw_backend.key("s", key="a")
    await raw_backend.abort("s")
    await raw_backend.close()
    assert isinstance(backend, DesktopBackend)

    # Backend exception becomes fail-closed handler_error.
    class BrokenBackend(FakeDesktopBackend):
        async def list_windows(self, session_id: str) -> list[dict[str, Any]]:
            del session_id
            raise RuntimeError("backend boom")

    broken = DesktopTool(backend=BrokenBackend(), blob_store=MemoryBlobStore())
    broken_result = await _call(
        _dispatcher(broken, gate=AllowGate()),
        "desktop.list_windows",
        {"session_id": "broken"},
        _ctx(),
    )
    assert broken_result.ok is False
    assert broken_result.error_code == "handler_error"
    assert "backend boom" in (broken_result.error or "")

    # Direct policy violation is explicit.
    policy_tool = DesktopTool(
        backend=FakeDesktopBackend(),
        blob_store=MemoryBlobStore(),
        allowed_screens=("primary",),
    )
    target = policy_tool._resolve_target("desktop.screenshot", {"screen": "other"})
    assert target is not None
    with pytest.raises(DesktopPolicyError):
        policy_tool._enforce_target_allowlist(target)
