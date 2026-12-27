"""tau/beta: Linux/X11 DesktopBackend unit/fake + optional real smoke."""

from __future__ import annotations

import os
import sys
from collections.abc import Sequence
from typing import Any

import pytest

from hellen_harness.beta.public.desktop import (
    DesktopSessionError,
    DesktopUnavailableError,
    X11DesktopBackend,
)
from hellen_harness.psi.contracts.beta import X11DesktopBackend as ExportedX11Backend

PNG = b"\x89PNG\r\n\x1a\n" + b"\x00" * 16


class _FakeX11Lib:
    def __init__(self, *, open_display: Any = None) -> None:
        self.open_display = open_display if open_display is not None else lambda name: 123
        self.closed = 0

    def XOpenDisplay(self, name: bytes) -> Any:  # noqa: N802
        return self.open_display(name)

    def XCloseDisplay(self, display: Any) -> int:  # noqa: N802
        self.closed += 1
        return 0

    def XDefaultRootWindow(self, display: Any) -> int:  # noqa: N802
        return 1

    def XQueryTree(self, *args: Any) -> int:  # noqa: N802
        return 1

    def XFree(self, ptr: Any) -> int:  # noqa: N802
        return 0


class _FakeXtstLib:
    pass


class FakeX11DesktopBackend(X11DesktopBackend):
    def __init__(
        self,
        *,
        which: Any = None,
        runner: Any = None,
        screenshot_timeout_s: float | None = 2.0,
    ) -> None:
        super().__init__(
            display=":99",
            env={"DISPLAY": ":99"},
            platform="linux",
            which=which or (lambda name: "/usr/bin/import" if name == "import" else None),
            runner=runner,
            screenshot_timeout_s=screenshot_timeout_s,
        )
        self.ready_calls = 0
        self.focus_calls: list[int] = []
        self.click_events: list[tuple[int, int, str]] = []
        self.text_events: list[str] = []
        self.key_events: list[tuple[str, Sequence[str]]] = []
        self.import_calls: list[list[str]] = []
        self.active_id: int | None = 0x65
        self.children = [101, 102, 103, 104]
        self.query_error: Exception | None = None

    async def _ensure_ready(self) -> None:
        if self._closed:
            raise DesktopUnavailableError("X11 desktop backend is closed")
        self.ready_calls += 1
        self._display_handle = object()

    def _root_window(self, display: Any) -> int:
        return 100

    def _query_window_children(self, display: Any, window: int) -> list[int]:
        if self.query_error is not None:
            raise self.query_error
        return list(self.children)

    def _fetch_window_title(self, display: Any, window: int) -> str:
        return {101: "Editor", 103: "Secret Vault"}.get(window, "")

    def _fetch_window_class(self, display: Any, window: int) -> str:
        return {101: "EditorApp", 103: "VaultApp"}.get(window, "")

    def _fetch_window_geometry(
        self,
        display: Any,
        window: int,
    ) -> tuple[int, int, int, int] | None:
        return {
            101: (10, 20, 800, 600),
            102: (0, 0, 0, 0),
            103: (0, 30, 300, 200),
        }.get(window)

    def _focus_symbols_available(self) -> bool:
        return True

    def _focus_window_id(self, window_id: int) -> None:
        self.focus_calls.append(window_id)

    def _get_active_window_id(self) -> int | None:
        return self.active_id

    def _send_click_events(self, x: int, y: int, button: str) -> None:
        self.click_events.append((x, y, button))

    def _send_text_events(self, text: str) -> None:
        self.text_events.append(text)

    def _send_key_events(self, key: str, modifiers: Sequence[str]) -> None:
        self.key_events.append((key, tuple(modifiers)))

    async def _run_import(self, argv: Sequence[str]) -> bytes:
        self.import_calls.append(list(argv))
        return PNG


def test_x11_exports_and_metadata_defaults() -> None:
    assert ExportedX11Backend is X11DesktopBackend
    backend = X11DesktopBackend(display=":99", platform="linux")
    assert backend.display == ":99"
    assert backend._key_keysym_name("enter") == "Return"
    assert backend._key_keysym_name("a") == "a"
    assert backend._modifier_keysym_names(("ctrl", "shift")) == [
        "Control_L",
        "Shift_L",
    ]
    assert backend._parse_xid("0x65") == 0x65
    assert backend._parse_xid(101) == 101
    with pytest.raises(DesktopSessionError):
        backend._parse_xid("not-an-id")


async def test_x11_unavailable_fail_closed_display_platform_libs() -> None:
    with pytest.raises(DesktopUnavailableError, match="Linux"):
        await X11DesktopBackend(display=":0", platform="darwin").ensure_available()
    with pytest.raises(DesktopUnavailableError, match="Linux"):
        await X11DesktopBackend(display=":0", platform="win32").ensure_available()
    with pytest.raises(DesktopUnavailableError, match="DISPLAY"):
        await X11DesktopBackend(platform="linux", env={}).ensure_available()
    with pytest.raises(DesktopUnavailableError, match="Wayland"):
        await X11DesktopBackend(
            platform="linux",
            env={"WAYLAND_DISPLAY": "wayland-0"},
        ).ensure_available()

    def broken_loader(name: str) -> Any:
        raise OSError("missing library")

    with pytest.raises(DesktopUnavailableError, match="libX11"):
        await X11DesktopBackend(
            display=":0",
            platform="linux",
            env={"DISPLAY": ":0"},
            loader=broken_loader,
        ).ensure_available()

    with pytest.raises(DesktopUnavailableError, match="missing symbol"):
        await X11DesktopBackend(
            display=":0",
            platform="linux",
            env={"DISPLAY": ":0"},
            x11_lib=object(),
            xtst_lib=_FakeXtstLib(),
        ).ensure_available()

    with pytest.raises(DesktopUnavailableError, match="display is unavailable"):
        await X11DesktopBackend(
            display=":missing",
            platform="linux",
            env={"DISPLAY": ":missing"},
            x11_lib=_FakeX11Lib(open_display=lambda name: None),
            xtst_lib=_FakeXtstLib(),
        ).ensure_available()


async def test_x11_fake_list_windows_fields_geometry_and_filters() -> None:
    backend = FakeX11DesktopBackend()
    windows = await backend.list_windows("s1")
    assert [item["id"] for item in windows] == ["0x65", "0x67"]
    first = windows[0]
    assert first["window_id"] == "0x65"
    assert first["xid"] == 101
    assert first["title"] == "Editor"
    assert first["class"] == first["class_name"] == first["app"] == "EditorApp"
    assert first["geometry"] == {"x": 10, "y": 20, "width": 800, "height": 600}
    assert (first["x"], first["y"], first["width"], first["height"]) == (
        10,
        20,
        800,
        600,
    )
    # Zero geometry / failed geometry windows are filtered out.
    assert all(item["xid"] not in {102, 104} for item in windows)
    assert backend.ready_calls == 1

    by_class = await backend.list_windows("s1", filters={"class": "vault"})
    assert [item["xid"] for item in by_class] == [103]
    by_title = await backend.list_windows("s1", filters={"title": "Editor"})
    assert [item["xid"] for item in by_title] == [101]
    by_id = await backend.list_windows("s1", filters={"id": "0x67"})
    assert [item["xid"] for item in by_id] == [103]
    by_width = await backend.list_windows("s1", filters={"min_width": 500})
    assert [item["xid"] for item in by_width] == [101]
    by_position = await backend.list_windows("s1", filters={"x": 0})
    assert [item["xid"] for item in by_position] == [103]
    by_glob = await backend.list_windows("s1", filters={"class": "Vault*"})
    assert [item["xid"] for item in by_glob] == [103]

    backend.query_error = OSError("XQueryTree failed")
    with pytest.raises(DesktopSessionError, match="list windows|XQueryTree"):
        await backend.list_windows("s1")


async def test_x11_fake_input_focus_active_and_errors() -> None:
    backend = FakeX11DesktopBackend()
    clicked = await backend.click(
        "s1",
        12,
        34,
        button="right",
        window_id="0x65",
    )
    assert clicked == {"clicked": True, "x": 12, "y": 34, "button": "right"}
    assert backend.focus_calls == [101]
    assert backend.click_events == [(12, 34, "right")]

    await backend.click("s1", 1, 2)
    assert backend.focus_calls == [101]  # no target window -> no focus
    assert backend.click_events[-1] == (1, 2, "left")

    typed = await backend.type_text("s1", text="Hi", window_id="0x67")
    assert typed == {"typed": True, "characters": 2}
    assert backend.focus_calls == [101, 103]
    assert backend.text_events == ["Hi"]

    pressed = await backend.key(
        "s1",
        key="c",
        modifiers=("ctrl",),
        window_id="0x65",
    )
    assert pressed == {"pressed": True, "key": "c", "modifiers": ["ctrl"]}
    assert backend.key_events == [("c", ("ctrl",))]
    assert backend.focus_calls == [101, 103, 101]

    assert await backend.active_window() == "0x65"
    assert await backend.get_active_window("s1") == "0x65"
    backend.active_id = 0
    assert await backend.active_window() is None
    focused = await backend.focus_window("0x67")
    assert focused == {"focused": True, "window_id": "0x67"}
    assert backend.focus_calls[-1] == 103

    with pytest.raises(DesktopSessionError):
        await backend.click("s1", -1, 0)
    with pytest.raises(DesktopSessionError):
        await backend.click("s1", 0, 0, window_id="not-an-id")
    with pytest.raises(DesktopSessionError):
        await backend.key("s1", key="")

    await backend.close()
    assert backend._closed is True
    with pytest.raises(DesktopUnavailableError, match="closed"):
        await backend.list_windows("s1")
    await backend.close()  # idempotent


async def test_x11_fake_screenshot_argv_png_and_fail_closed() -> None:
    backend = FakeX11DesktopBackend()
    data = await backend.screenshot("s1", screen="primary")
    assert data == PNG
    assert backend.import_calls[-1] == [
        "/usr/bin/import",
        "-display",
        ":99",
        "-window",
        "root",
        "png:-",
    ]
    window_data = await backend.screenshot("s1", window_id="0x65")
    assert window_data == PNG
    assert backend.import_calls[-1] == [
        "/usr/bin/import",
        "-display",
        ":99",
        "-window",
        "0x65",
        "png:-",
    ]

    with pytest.raises(DesktopUnavailableError, match="import"):
        await FakeX11DesktopBackend(which=lambda name: None).screenshot("s1")

    class BadPngBackend(FakeX11DesktopBackend):
        async def _run_import(self, argv: Sequence[str]) -> bytes:
            self.import_calls.append(list(argv))
            return b"not-png"

    with pytest.raises(DesktopSessionError, match="PNG"):
        await BadPngBackend().screenshot("s1")

    # Base _run_import supports injectable runner and env DISPLAY.
    runner_calls: list[tuple[list[str], dict[str, str]]] = []

    def runner(argv: list[str], env: dict[str, str]) -> bytes:
        runner_calls.append((argv, env))
        return PNG

    class RunnerBackend(FakeX11DesktopBackend):
        async def _run_import(self, argv: Sequence[str]) -> bytes:
            # Call the base implementation directly through a fresh instance-like
            # wrapper method is complex; invoke X11DesktopBackend._run_import.
            return await X11DesktopBackend._run_import(self, argv)

    runner_backend = RunnerBackend(runner=runner)
    assert await runner_backend.screenshot("s1") == PNG
    assert runner_calls
    argv, env = runner_calls[0]
    assert argv[0] == "/usr/bin/import"
    assert env["DISPLAY"] == ":99"

    def broken_runner(argv: list[str]) -> bytes:
        del argv
        raise RuntimeError("image command failed")

    class BrokenRunnerBackend(FakeX11DesktopBackend):
        async def _run_import(self, argv: Sequence[str]) -> bytes:
            return await X11DesktopBackend._run_import(self, argv)

    with pytest.raises(DesktopSessionError, match="screenshot runner"):
        await BrokenRunnerBackend(runner=broken_runner).screenshot("s1")


async def test_x11_screenshot_import_failure_falls_back_to_ffmpeg() -> None:
    which = lambda name: {  # noqa: E731
        "import": "/usr/bin/import",
        "ffmpeg": "/usr/bin/ffmpeg",
    }.get(name)
    calls: list[tuple[str, list[str]]] = []

    class FallbackBackend(FakeX11DesktopBackend):
        async def _run_import(self, argv: Sequence[str]) -> bytes:
            calls.append(("import", list(argv)))
            raise DesktopSessionError("ImageMagick import failed")

        async def _run_ffmpeg(self, argv: Sequence[str]) -> bytes:
            calls.append(("ffmpeg", list(argv)))
            return PNG

    backend = FallbackBackend(which=which)
    assert await backend.screenshot("s1", screen="primary") == PNG
    assert [name for name, _ in calls] == ["import", "ffmpeg"]
    assert calls[0][1] == [
        "/usr/bin/import",
        "-display",
        ":99",
        "-window",
        "root",
        "png:-",
    ]
    assert calls[1][1] == [
        "/usr/bin/ffmpeg",
        "-hide_banner",
        "-loglevel",
        "error",
        "-f",
        "x11grab",
        "-i",
        ":99",
        "-frames:v",
        "1",
        "-f",
        "image2pipe",
        "-vcodec",
        "png",
        "pipe:1",
    ]


async def test_x11_screenshot_import_non_png_falls_back_to_ffmpeg() -> None:
    which = lambda name: "/usr/bin/ffmpeg" if name == "ffmpeg" else None  # noqa: E731
    calls: list[str] = []

    class FallbackBackend(FakeX11DesktopBackend):
        async def _run_ffmpeg(self, argv: Sequence[str]) -> bytes:
            calls.append(list(argv)[0])
            return PNG

    backend = FallbackBackend(which=which)
    assert await backend.screenshot("s1", window_id="0x65") == PNG
    assert calls == ["/usr/bin/ffmpeg"]

    # Import present but returns non-PNG; ffmpeg fallback still succeeds.
    both = lambda name: {  # noqa: E731
        "import": "/usr/bin/import",
        "ffmpeg": "/usr/bin/ffmpeg",
    }.get(name)
    calls.clear()

    class BothBackend(FallbackBackend):
        async def _run_import(self, argv: Sequence[str]) -> bytes:
            calls.append("import")
            return b"not-png"

    backend_both = BothBackend(which=both)
    assert await backend_both.screenshot("s1") == PNG
    assert calls == ["import", "/usr/bin/ffmpeg"]


async def test_x11_screenshot_ffmpeg_runner_env_and_fail_closed() -> None:
    runner_calls: list[tuple[list[str], dict[str, str]]] = []

    def runner(argv: list[str], env: dict[str, str]) -> bytes:
        runner_calls.append((argv, env))
        return PNG

    class RunnerBackend(FakeX11DesktopBackend):
        async def _run_import(self, argv: Sequence[str]) -> bytes:
            return await X11DesktopBackend._run_command(self, argv)

        async def _run_ffmpeg(self, argv: Sequence[str]) -> bytes:
            return await X11DesktopBackend._run_command(self, argv)

    which = lambda name: "/usr/bin/ffmpeg" if name == "ffmpeg" else None  # noqa: E731
    backend = RunnerBackend(which=which, runner=runner)
    assert await backend.screenshot("s1") == PNG
    assert runner_calls
    argv, env = runner_calls[0]
    assert argv == [
        "/usr/bin/ffmpeg",
        "-hide_banner",
        "-loglevel",
        "error",
        "-f",
        "x11grab",
        "-i",
        ":99",
        "-frames:v",
        "1",
        "-f",
        "image2pipe",
        "-vcodec",
        "png",
        "pipe:1",
    ]
    assert env["DISPLAY"] == ":99"

    # Missing both providers is unavailable fail-closed.
    with pytest.raises(DesktopUnavailableError, match="import|ffmpeg"):
        await FakeX11DesktopBackend(which=lambda name: None).screenshot("s1")

    # Non-PNG from ffmpeg fails closed.
    class BadFfmpegBackend(FakeX11DesktopBackend):
        async def _run_ffmpeg(self, argv: Sequence[str]) -> bytes:
            return b"not-png"

    with pytest.raises(DesktopSessionError, match="ffmpeg.*PNG|PNG"):
        await BadFfmpegBackend(which=which).screenshot("s1")

    # Error from ffmpeg (with no import) fails closed.
    class BrokenFfmpegBackend(FakeX11DesktopBackend):
        async def _run_ffmpeg(self, argv: Sequence[str]) -> bytes:
            raise DesktopSessionError("ffmpeg exit 1")

    with pytest.raises(DesktopSessionError, match="ffmpeg failed|ffmpeg"):
        await BrokenFfmpegBackend(which=which).screenshot("s1")


async def test_x11_screenshot_import_timeout_falls_back_to_ffmpeg() -> None:
    import asyncio

    which = lambda name: {  # noqa: E731
        "import": "/usr/bin/import",
        "ffmpeg": "/usr/bin/ffmpeg",
    }.get(name)
    calls: list[str] = []

    class SlowImportBackend(FakeX11DesktopBackend):
        async def _run_import(self, argv: Sequence[str]) -> bytes:
            calls.append("import")
            await asyncio.sleep(0.2)
            return PNG

        async def _run_ffmpeg(self, argv: Sequence[str]) -> bytes:
            calls.append("ffmpeg")
            return PNG

    backend = SlowImportBackend(which=which, screenshot_timeout_s=0.05)
    assert await backend.screenshot("s1") == PNG
    assert calls == ["import", "ffmpeg"]


@pytest.mark.skipif(
    not (
        sys.platform.startswith("linux")
        and os.environ.get("DISPLAY")
        and os.environ.get("HELLEN_DESKTOP_X11_REAL_SMOKE") == "1"
    ),
    reason=(
        "real X11 smoke is opt-in via HELLEN_DESKTOP_X11_REAL_SMOKE=1 "
        "(default skip; never invokes input devices or screen capture)"
    ),
)
async def test_x11_real_smoke_if_available() -> None:
    """Opt-in smoke: only enumerate windows, never inject input/capture screen."""
    backend = X11DesktopBackend()
    try:
        await backend.ensure_available()
    except DesktopUnavailableError as error:
        pytest.skip(f"X11 desktop backend unavailable: {error}")
    try:
        windows = await backend.list_windows("smoke")
        assert isinstance(windows, list)
        for window in windows:
            assert "id" in window
            assert "title" in window
            assert "class" in window
            assert "geometry" in window
    finally:
        await backend.close()
