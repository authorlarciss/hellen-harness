"""tau/beta: ADR-0005 workspace observation store/write/symlink/binary/delete/move."""

from __future__ import annotations

import os
import stat
from pathlib import Path
from typing import Any

import pytest

import hellen_harness.beta.public.builtin_tools as builtin_tools
from hellen_harness.beta.public.builtin_tools import (
    DEFAULT_WORKSPACE_OBSERVATION_STORE,
    WorkspaceObservationStore,
    WorkspaceTool,
)
from hellen_harness.psi.contracts.alpha import (
    ToolCall,
    ToolContext,
    ToolResult,
)
from hellen_harness.psi.contracts.beta import ToolDispatcher, ToolRegistry


class AllowGate:
    def check(self, spec: object, call: object, context: object) -> bool:
        return True


def _ctx(scopes: set[str] | None = None) -> ToolContext:
    return ToolContext(scopes=frozenset(scopes or {"workspace.read", "workspace.write"}))


def _dispatcher(tool: WorkspaceTool) -> ToolDispatcher:
    return ToolDispatcher(
        ToolRegistry(builtins=[tool]),
        approval_gate=AllowGate(),
    )


async def _call_tool(
    tool: WorkspaceTool,
    name: str,
    arguments: dict[str, Any],
) -> ToolResult:
    return await _dispatcher(tool).execute(
        ToolCall(id="c1", name=name, arguments=arguments),
        _ctx(),
    )


async def _direct(
    tool: WorkspaceTool,
    name: str,
    arguments: dict[str, Any],
) -> ToolResult:
    return await tool.call(
        ToolCall(id="c1", name=name, arguments=arguments),
        _ctx(),
    )


async def test_observation_store_cross_instance_injected_stat_and_read(
    tmp_path: Path,
) -> None:
    root = tmp_path / "ws"
    root.mkdir()
    target = root / "file.txt"
    target.write_text("v1\n", encoding="utf-8")
    store = WorkspaceObservationStore()
    tool1 = WorkspaceTool(root=root, observation_store=store)
    tool2 = WorkspaceTool(root=root, observation_store=store)
    assert tool1.observation_store is store
    assert tool2.observation_store is store

    # Read in one instance registers canonical path/version usable by another.
    read = await _call_tool(tool1, "workspace.read", {"path": "file.txt"})
    assert read.ok is True
    observation = store.get(target)
    assert observation is not None
    assert observation.path == str(target.resolve())
    assert observation.version
    assert store.version(target) == observation.version
    assert target in store
    assert len(store) >= 1
    assert store.matches(target, observation.version)

    write = await _call_tool(tool2, "workspace.write", {"path": "file.txt", "content": "v2\n"})
    assert write.ok is True
    assert write.output["created"] is False
    assert target.read_text(encoding="utf-8") == "v2\n"
    assert store.version(target) != observation.version

    # stat also registers observation usable cross-instance.
    stat_result = await _direct(tool2, "workspace.stat", {"path": "file.txt"})
    assert stat_result.ok is True
    assert stat_result.output["kind"] == "file"
    assert stat_result.output["version"] == store.version(target)
    tool1_edit = WorkspaceTool(root=root, observation_store=store)
    edit = await _call_tool(
        tool1_edit,
        "workspace.edit",
        {"path": "file.txt", "old_string": "v2", "new_string": "v3"},
    )
    assert edit.ok is True
    assert target.read_text(encoding="utf-8") == "v3\n"

    # Injected stores are isolated; default store is shared across instances.
    isolated = WorkspaceTool(root=root, store=WorkspaceObservationStore())
    with pytest.raises(PermissionError):
        await _direct(
            isolated,
            "workspace.write",
            {"path": "file.txt", "content": "denied"},
        )
    assert target.read_text(encoding="utf-8") == "v3\n"

    default_target = root / "default.txt"
    default_target.write_text("d1", encoding="utf-8")
    DEFAULT_WORKSPACE_OBSERVATION_STORE.clear()
    default1 = WorkspaceTool(root=root)
    default2 = WorkspaceTool(root=root)
    await _direct(default1, "workspace.read", {"path": "default.txt"})
    default_write = await _direct(
        default2,
        "workspace.write",
        {"path": "default.txt", "content": "d2"},
    )
    assert default_write.ok is True
    assert default_target.read_text(encoding="utf-8") == "d2"
    DEFAULT_WORKSPACE_OBSERVATION_STORE.clear()

    # Store direct observe/check/remove semantics.
    direct_store = WorkspaceObservationStore()
    obs = direct_store.observe(tmp_path / "x.txt", "version-1")
    assert obs.path.endswith("x.txt")
    assert direct_store.check(tmp_path / "x.txt", "version-1") == obs
    assert direct_store.check(tmp_path / "x.txt", "other") is None
    assert direct_store.remove(tmp_path / "x.txt") == obs
    assert direct_store.get(tmp_path / "x.txt") is None


async def test_workspace_write_create_read_before_overwrite_stale_mode_atomic(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    root = tmp_path / "ws"
    root.mkdir()
    tool = WorkspaceTool(root=root)

    # Legacy behavior: new file create needs no prior observation.
    created = await _call_tool(
        tool,
        "workspace.write",
        {"path": "nested/new.txt", "content": "new"},
    )
    assert created.ok is True
    assert created.output["created"] is True
    assert (root / "nested" / "new.txt").read_text(encoding="utf-8") == "new"

    # Existing file overwrite requires observation/version.
    existing = root / "existing.txt"
    existing.write_text("old", encoding="utf-8")
    existing.chmod(0o640)
    with pytest.raises(PermissionError, match="read"):
        await _direct(tool, "workspace.write", {"path": "existing.txt", "content": "bad"})
    assert existing.read_text(encoding="utf-8") == "old"

    await _direct(tool, "workspace.read", {"path": "existing.txt"})
    # Stale version after external modification is rejected.
    existing.write_text("external", encoding="utf-8")
    with pytest.raises(ValueError, match="stale"):
        await _direct(tool, "workspace.write", {"path": "existing.txt", "content": "bad"})
    assert existing.read_text(encoding="utf-8") == "external"

    # Fresh observation succeeds; mode is preserved and no temp files remain.
    existing.chmod(0o640)
    await _direct(tool, "workspace.read", {"path": "existing.txt"})
    written = await _direct(
        tool,
        "workspace.write",
        {"path": "existing.txt", "content": "updated"},
    )
    assert written.ok is True
    assert written.output["created"] is False
    assert existing.read_text(encoding="utf-8") == "updated"
    assert stat.S_IMODE(existing.stat().st_mode) == 0o640
    assert not [item for item in root.iterdir() if item.suffix == ".tmp"]

    # Atomic failure keeps old content and cleans temp file.
    await _direct(tool, "workspace.read", {"path": "existing.txt"})
    original_replace = os.replace

    def failing_replace(src: object, dst: object) -> None:
        raise OSError("replace boom")

    monkeypatch.setattr(os, "replace", failing_replace)
    with pytest.raises(OSError, match="replace boom"):
        await tool.call(
            ToolCall(
                id="atomic-fail",
                name="workspace.write",
                arguments={"path": "existing.txt", "content": "partial"},
            ),
            _ctx(),
        )
    monkeypatch.setattr(os, "replace", original_replace)
    assert existing.read_text(encoding="utf-8") == "updated"
    assert not [item for item in root.iterdir() if item.suffix == ".tmp"]


async def test_workspace_write_binary_update_reject_and_symlink_stability(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    root = tmp_path / "ws"
    root.mkdir()
    tool = WorkspaceTool(root=root)
    binary = root / "blob.bin"
    binary.write_bytes(b"\x00\xffbinary")
    stat_result = await _direct(tool, "workspace.stat", {"path": "blob.bin"})
    assert stat_result.ok is True
    with pytest.raises(ValueError, match="binary"):
        await _direct(tool, "workspace.write", {"path": "blob.bin", "content": "text"})
    assert binary.read_bytes() == b"\x00\xffbinary"
    with pytest.raises(ValueError, match="binary"):
        await _direct(
            tool,
            "workspace.edit",
            {"path": "blob.bin", "old_string": "x", "new_string": "y"},
        )
    patch = """*** Begin Patch
*** Update File: blob.bin
@@
-x
+y
*** End Patch"""
    with pytest.raises(ValueError, match="binary"):
        await _direct(tool, "workspace.apply_patch", {"input": patch})

    # Symlink inside workspace: observation is keyed by canonical real path;
    # writing through link updates target and preserves the symlink.
    target = root / "target.txt"
    target.write_text("link-old", encoding="utf-8")
    link = root / "link.txt"
    link.symlink_to(target.name)
    tool_link = WorkspaceTool(root=root)
    await _direct(tool_link, "workspace.read", {"path": "link.txt"})
    assert tool_link.observation_store.get(target) is not None
    assert tool_link.observation_store.get(link) is not None  # canonical resolves target
    written = await _direct(
        tool_link,
        "workspace.write",
        {"path": "link.txt", "content": "link-new"},
    )
    assert written.ok is True
    assert link.is_symlink()
    assert target.read_text(encoding="utf-8") == "link-new"

    # Retargeting symlink after read refuses stale/other-target write.
    other = root / "other.txt"
    other.write_text("other-old", encoding="utf-8")
    multi_store = WorkspaceObservationStore()
    tool_multi = WorkspaceTool(root=root, observation_store=multi_store)
    await _direct(tool_multi, "workspace.read", {"path": "link.txt"})
    link.unlink()
    link.symlink_to(other.name)
    with pytest.raises(PermissionError):
        await _direct(tool_multi, "workspace.write", {"path": "link.txt", "content": "bad"})
    assert other.read_text(encoding="utf-8") == "other-old"
    assert target.read_text(encoding="utf-8") == "link-new"

    # Symlink change during atomic write (right before replace) refuses and
    # leaves no temp file.
    await _direct(tool_multi, "workspace.stat", {"path": "link.txt"})
    original_atomic = builtin_tools._atomic_write

    def swap_then_atomic(path: Path, data: bytes, **kwargs: Any) -> None:
        link.unlink()
        link.symlink_to(target.name)
        original_atomic(path, data, **kwargs)

    monkeypatch.setattr(builtin_tools, "_atomic_write", swap_then_atomic)
    with pytest.raises(PermissionError, match="symlink"):
        await _direct(tool_multi, "workspace.write", {"path": "link.txt", "content": "bad"})
    monkeypatch.setattr(builtin_tools, "_atomic_write", original_atomic)
    assert other.read_text(encoding="utf-8") == "other-old"
    assert not [item for item in root.iterdir() if item.suffix == ".tmp"]

    # Symlink escaping workspace root is refused.
    outside = tmp_path / "outside.txt"
    outside.write_text("outside", encoding="utf-8")
    escape = root / "escape.txt"
    escape.symlink_to(outside)
    with pytest.raises(PermissionError, match="escapes workspace root"):
        await _direct(tool, "workspace.read", {"path": "escape.txt"})


async def test_edit_apply_patch_delete_move_use_shared_observation_store(
    tmp_path: Path,
) -> None:
    root = tmp_path / "ws"
    root.mkdir()
    a = root / "a.txt"
    a.write_text("a\n", encoding="utf-8")
    b = root / "b.txt"
    b.write_text("b\n", encoding="utf-8")
    store = WorkspaceObservationStore()
    reader = WorkspaceTool(root=root, observation_store=store)
    writer = WorkspaceTool(root=root, observation_store=store)

    # Edit cross-instance uses shared store.
    with pytest.raises(PermissionError):
        await _direct(
            writer,
            "workspace.edit",
            {"path": "a.txt", "old_string": "a", "new_string": "A"},
        )
    await _direct(reader, "workspace.read", {"path": "a.txt"})
    edited = await _direct(
        writer,
        "workspace.edit",
        {"path": "a.txt", "old_string": "a", "new_string": "A"},
    )
    assert edited.ok is True
    assert a.read_text(encoding="utf-8") == "A\n"

    # apply_patch update uses shared store, stale version refused.
    patch = """*** Begin Patch
*** Update File: a.txt
@@
-A
+B
*** End Patch"""
    a.write_text("external\n", encoding="utf-8")
    with pytest.raises(ValueError, match="stale"):
        await _direct(writer, "workspace.apply_patch", {"input": patch})
    await _direct(reader, "workspace.read", {"path": "a.txt"})
    # External change after read -> stale.
    a.write_text("A\n", encoding="utf-8")
    with pytest.raises(ValueError, match="stale"):
        await _direct(writer, "workspace.apply_patch", {"input": patch})
    await _direct(reader, "workspace.stat", {"path": "a.txt"})
    patched = await _direct(writer, "workspace.apply_patch", {"input": patch})
    assert patched.ok is True
    assert a.read_text(encoding="utf-8") == "B\n"

    # apply_patch add create needs no observation and registers it.
    add_patch = """*** Begin Patch
*** Add File: added.txt
+added
*** End Patch"""
    added = await _direct(writer, "workspace.apply_patch", {"input": add_patch})
    assert added.ok is True
    assert (root / "added.txt").read_text(encoding="utf-8") == "added\n"
    assert store.version(root / "added.txt") is not None

    # apply_patch delete requires observation.
    delete_patch = """*** Begin Patch
*** Delete File: added.txt
*** End Patch"""
    fresh_writer = WorkspaceTool(root=root, observation_store=WorkspaceObservationStore())
    with pytest.raises(PermissionError):
        await _direct(fresh_writer, "workspace.apply_patch", {"input": delete_patch})
    deleted = await _direct(writer, "workspace.apply_patch", {"input": delete_patch})
    assert deleted.ok is True
    assert not (root / "added.txt").exists()
    assert store.version(root / "added.txt") is None

    # apply_patch move requires observation.
    move_patch = """*** Begin Patch
*** Update File: b.txt
*** Move to: moved.txt
*** End Patch"""
    fresh_writer2 = WorkspaceTool(root=root, observation_store=WorkspaceObservationStore())
    with pytest.raises(PermissionError):
        await _direct(fresh_writer2, "workspace.apply_patch", {"input": move_patch})
    await _direct(reader, "workspace.read", {"path": "b.txt"})
    moved = await _direct(writer, "workspace.apply_patch", {"input": move_patch})
    assert moved.ok is True
    assert not b.exists()
    assert (root / "moved.txt").read_text(encoding="utf-8") == "b\n"

    # Standalone delete/move require observation; move preserves content/store.
    (root / "one.txt").write_text("one", encoding="utf-8")
    (root / "two.txt").write_text("two", encoding="utf-8")
    fresh = WorkspaceTool(root=root, observation_store=store)
    with pytest.raises(PermissionError):
        await _direct(fresh, "workspace.delete", {"path": "two.txt"})
    with pytest.raises(PermissionError):
        await _direct(
            fresh,
            "workspace.move",
            {"path": "one.txt", "destination": "renamed.txt"},
        )
    await _direct(fresh, "workspace.stat", {"path": "one.txt"})
    await _direct(fresh, "workspace.read", {"path": "two.txt"})
    moved_file = await _direct(
        fresh,
        "workspace.move",
        {"source": "one.txt", "destination": "renamed.txt"},
    )
    assert moved_file.ok is True
    assert (root / "renamed.txt").read_text(encoding="utf-8") == "one"
    assert not (root / "one.txt").exists()
    assert store.version(root / "renamed.txt") is not None
    assert store.version(root / "one.txt") is None
    # Destination exists refused.
    with pytest.raises(ValueError, match="exists"):
        await _direct(
            fresh,
            "workspace.move",
            {"path": "two.txt", "destination": "renamed.txt"},
        )
    deleted_file = await _direct(fresh, "workspace.delete", {"path": "two.txt"})
    assert deleted_file.ok is True
    assert not (root / "two.txt").exists()
    assert store.version(root / "two.txt") is None

    # Legacy dispatcher create new file without read still works.
    legacy = await _call_tool(
        WorkspaceTool(root=root),
        "workspace.write",
        {"path": "legacy-new.txt", "content": "legacy"},
    )
    assert legacy.ok is True
    assert (root / "legacy-new.txt").read_text(encoding="utf-8") == "legacy"
