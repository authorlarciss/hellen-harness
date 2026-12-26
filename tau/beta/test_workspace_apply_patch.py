"""tau/beta: workspace.apply_patch Codex/DSH format."""

from __future__ import annotations

from pathlib import Path

import pytest

from hellen_harness.beta.public.builtin_tools import WorkspaceTool
from hellen_harness.psi.contracts.alpha import (
    ApprovalRequiredError,
    PolicyDeniedError,
    ToolCall,
    ToolContext,
    ToolResult,
)
from hellen_harness.psi.contracts.beta import ToolDispatcher, ToolRegistry


class AllowGate:
    def check(self, spec: object, call: object, context: object) -> bool:
        return True


def _dispatcher(root: Path) -> tuple[ToolDispatcher, ToolContext, ToolContext]:
    tool = WorkspaceTool(root=root)
    dispatcher = ToolDispatcher(
        ToolRegistry(builtins=[tool]),
        approval_gate=AllowGate(),
    )
    return (
        dispatcher,
        ToolContext(scopes=frozenset({"workspace.read"})),
        ToolContext(scopes=frozenset({"workspace.read", "workspace.write"})),
    )


async def _call(
    dispatcher: ToolDispatcher,
    call_id: str,
    name: str,
    arguments: dict[str, object],
    context: ToolContext,
) -> ToolResult:
    return await dispatcher.execute(
        ToolCall(id=call_id, name=name, arguments=arguments),
        context,
    )


async def _read(
    dispatcher: ToolDispatcher,
    read_ctx: ToolContext,
    path: str,
    call_id: str = "r",
) -> None:
    result = await _call(dispatcher, call_id, "workspace.read", {"path": path}, read_ctx)
    assert result.ok is True, result.error


def test_workspace_apply_patch_spec() -> None:
    spec = next(
        item for item in WorkspaceTool.manifest.specs if item.name == "workspace.apply_patch"
    )
    assert spec.risk.value == "write"
    assert spec.requires_approval is True
    assert spec.scopes == ("workspace.write",)
    assert spec.input_schema["required"] == ["input"]


async def test_apply_patch_add_update_delete_move_and_diff(tmp_path: Path) -> None:
    root = tmp_path / "ws"
    root.mkdir()
    (root / "update.txt").write_text("a\nb\nc\n", encoding="utf-8")
    (root / "delete.txt").write_text("bye\n", encoding="utf-8")
    (root / "move_src.txt").write_text("move me\n", encoding="utf-8")
    dispatcher, read_ctx, write_ctx = _dispatcher(root)
    await _read(dispatcher, read_ctx, "update.txt", "r1")
    await _read(dispatcher, read_ctx, "delete.txt", "r2")
    await _read(dispatcher, read_ctx, "move_src.txt", "r3")

    patch = """*** Begin Patch
*** Add File: added.txt
+new line
+second line
*** Update File: update.txt
@@
 a
-b
+B
 c
*** Delete File: delete.txt
*** Update File: move_src.txt
*** Move to: moved/renamed.txt
@@
-move me
+move me
*** End Patch"""
    result = await _call(
        dispatcher,
        "p1",
        "workspace.apply_patch",
        {"input": patch},
        write_ctx,
    )
    assert result.ok is True, result.error
    output = result.output
    assert output["phase"] == "completed"
    assert (root / "added.txt").read_text(encoding="utf-8") == "new line\nsecond line\n"
    assert (root / "update.txt").read_text(encoding="utf-8") == "a\nB\nc\n"
    assert not (root / "delete.txt").exists()
    assert not (root / "move_src.txt").exists()
    assert (root / "moved" / "renamed.txt").read_text(encoding="utf-8") == "move me\n"
    assert "added.txt" in output["changed_files"]
    assert "update.txt" in output["changed_files"]
    assert "delete.txt" in output["changed_files"]
    assert "moved/renamed.txt" in output["changed_files"]
    assert "B" in output["diff"]
    assert list(root.rglob(".*.tmp")) == []


async def test_apply_patch_ambiguous_and_syntax_errors_write_nothing(tmp_path: Path) -> None:
    root = tmp_path / "ws"
    root.mkdir()
    (root / "dup.txt").write_text("x\nx\n", encoding="utf-8")
    dispatcher, read_ctx, write_ctx = _dispatcher(root)
    await _read(dispatcher, read_ctx, "dup.txt")
    ambiguous = """*** Begin Patch
*** Add File: should_not_exist.txt
+nope
*** Update File: dup.txt
@@
-x
+y
*** End Patch"""
    result = await _call(
        dispatcher,
        "p1",
        "workspace.apply_patch",
        {"input": ambiguous},
        write_ctx,
    )
    assert result.ok is False
    assert "ambiguous" in (result.error or "")
    assert not (root / "should_not_exist.txt").exists()
    assert (root / "dup.txt").read_text(encoding="utf-8") == "x\nx\n"

    syntax = await _call(
        dispatcher,
        "p2",
        "workspace.apply_patch",
        {"input": "*** Begin Patch\n*** Add File: x.txt\n+nope\n"},
        write_ctx,
    )
    assert syntax.ok is False
    assert not (root / "x.txt").exists()
    assert list(root.rglob(".*.tmp")) == []


async def test_apply_patch_read_before_write_stale_and_escape(tmp_path: Path) -> None:
    root = tmp_path / "ws"
    root.mkdir()
    (root / "file.txt").write_text("old\n", encoding="utf-8")
    outside = tmp_path / "outside.txt"
    outside.write_text("outside\n", encoding="utf-8")
    dispatcher, read_ctx, write_ctx = _dispatcher(root)

    no_read = """*** Begin Patch
*** Update File: file.txt
@@
-old
+new
*** End Patch"""
    result = await _call(dispatcher, "p1", "workspace.apply_patch", {"input": no_read}, write_ctx)
    assert result.ok is False
    assert "read" in (result.error or "").lower()
    assert (root / "file.txt").read_text(encoding="utf-8") == "old\n"

    await _read(dispatcher, read_ctx, "file.txt")
    (root / "file.txt").write_text("changed\n", encoding="utf-8")
    stale = await _call(dispatcher, "p2", "workspace.apply_patch", {"input": no_read}, write_ctx)
    assert stale.ok is False
    assert "stale" in (stale.error or "")
    assert (root / "file.txt").read_text(encoding="utf-8") == "changed\n"

    escape = """*** Begin Patch
*** Add File: ../escape.txt
+escape
*** Update File: file.txt
@@
-changed
+new
*** End Patch"""
    escaped = await _call(dispatcher, "p3", "workspace.apply_patch", {"input": escape}, write_ctx)
    assert escaped.ok is False
    assert "escapes workspace root" in (escaped.error or "")
    assert not (tmp_path / "escape.txt").exists()
    assert (root / "file.txt").read_text(encoding="utf-8") == "changed\n"


async def test_apply_patch_approval_and_scope(tmp_path: Path) -> None:
    root = tmp_path / "ws"
    root.mkdir()
    (root / "a.txt").write_text("a\n", encoding="utf-8")
    dispatcher, read_ctx, write_ctx = _dispatcher(root)
    await _read(dispatcher, read_ctx, "a.txt")
    patch = """*** Begin Patch
*** Update File: a.txt
@@
-a
+b
*** End Patch"""
    no_gate = ToolDispatcher(ToolRegistry(builtins=[WorkspaceTool(root=root)]))
    with pytest.raises(ApprovalRequiredError):
        await no_gate.execute(
            ToolCall(
                id="p1",
                name="workspace.apply_patch",
                arguments={"input": patch},
            ),
            write_ctx,
        )
    assert (root / "a.txt").read_text(encoding="utf-8") == "a\n"

    with pytest.raises(PolicyDeniedError):
        await dispatcher.execute(
            ToolCall(
                id="p2",
                name="workspace.apply_patch",
                arguments={"input": patch},
            ),
            read_ctx,
        )
    assert (root / "a.txt").read_text(encoding="utf-8") == "a\n"
