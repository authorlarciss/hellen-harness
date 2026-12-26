"""tau/beta: workspace.list/glob/grep/edit tools."""

from __future__ import annotations

import os
from pathlib import Path

import pytest

from hellen_harness.beta.public.builtin_tools import WorkspaceTool
from hellen_harness.psi.contracts.alpha import (
    ApprovalRequiredError,
    PolicyDeniedError,
    ToolCall,
    ToolContext,
    ToolResult,
    ToolRisk,
)
from hellen_harness.psi.contracts.beta import ToolDispatcher, ToolRegistry


class AllowGate:
    def check(self, spec: object, call: object, context: object) -> bool:
        return True


def _dispatcher(root: Path, **kwargs: object) -> tuple[ToolDispatcher, ToolContext, ToolContext]:
    tool = WorkspaceTool(root=root, **kwargs)  # type: ignore[arg-type]
    dispatcher = ToolDispatcher(
        ToolRegistry(builtins=[tool]),
        approval_gate=AllowGate(),
    )
    read_ctx = ToolContext(scopes=frozenset({"workspace.read"}))
    write_ctx = ToolContext(scopes=frozenset({"workspace.read", "workspace.write"}))
    return dispatcher, read_ctx, write_ctx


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


def test_workspace_tool_specs() -> None:
    specs = {spec.name: spec for spec in WorkspaceTool.manifest.specs}
    assert {
        "workspace.read",
        "workspace.list",
        "workspace.glob",
        "workspace.grep",
        "workspace.write",
        "workspace.edit",
    } <= set(specs)
    for name in ("workspace.read", "workspace.list", "workspace.glob", "workspace.grep"):
        assert specs[name].risk is ToolRisk.READ
        assert specs[name].requires_approval is False
        assert specs[name].scopes == ("workspace.read",)
    for name in ("workspace.write", "workspace.edit"):
        assert specs[name].risk is ToolRisk.WRITE
        assert specs[name].requires_approval is True
        assert specs[name].scopes == ("workspace.write",)
    assert "old_string" in specs["workspace.edit"].input_schema["properties"]
    assert "pattern" in specs["workspace.glob"].input_schema["required"]
    assert "pattern" in specs["workspace.grep"].input_schema["required"]


async def test_workspace_list_limits_and_path_escape(tmp_path: Path) -> None:
    root = tmp_path / "ws"
    root.mkdir()
    for name in ("a.txt", "b.txt", ".hidden.txt"):
        (root / name).write_text("x", encoding="utf-8")
    (root / "sub").mkdir()
    dispatcher, read_ctx, _ = _dispatcher(root, list_limit=2)
    result = await _call(dispatcher, "l1", "workspace.list", {"path": "."}, read_ctx)
    assert result.ok is True
    assert isinstance(result.output, dict)
    assert len(result.output["entries"]) == 2
    assert result.output["total"] == 4
    assert result.output["truncated"] is True

    outside = tmp_path / "outside.txt"
    outside.write_text("nope", encoding="utf-8")
    escaped = await _call(dispatcher, "l2", "workspace.list", {"path": ".."}, read_ctx)
    assert escaped.ok is False
    assert "escapes workspace root" in (escaped.error or "")


async def test_workspace_glob_hidden_vcs_mtime_limit_and_escape(tmp_path: Path) -> None:
    root = tmp_path / "ws"
    root.mkdir()
    old = root / "old.txt"
    new = root / ".hidden.txt"
    old.write_text("old", encoding="utf-8")
    new.write_text("new", encoding="utf-8")
    os.utime(old, (1_700_000_000, 1_700_000_000))
    os.utime(new, (1_700_000_100, 1_700_000_100))
    (root / "sub").mkdir()
    (root / "sub" / "nested.txt").write_text("nested", encoding="utf-8")
    (root / ".git").mkdir()
    (root / ".git" / "config.txt").write_text("secret", encoding="utf-8")
    outside = tmp_path / "outside.txt"
    outside.write_text("escape", encoding="utf-8")

    dispatcher, read_ctx, _ = _dispatcher(root, glob_limit=1)
    result = await _call(
        dispatcher,
        "g1",
        "workspace.glob",
        {"pattern": "*.txt"},
        read_ctx,
    )
    assert result.ok is True
    assert isinstance(result.output, dict)
    assert result.output["paths"] == [".hidden.txt"]
    assert result.output["total"] == 2
    assert result.output["truncated"] is True

    recursive_dispatcher, recursive_ctx, _ = _dispatcher(root)
    recursive = await _call(
        recursive_dispatcher,
        "g2",
        "workspace.glob",
        {"pattern": "**/*.txt", "limit": 10},
        recursive_ctx,
    )
    assert recursive.ok is True
    paths = recursive.output["paths"]
    assert ".hidden.txt" in paths
    assert "sub/nested.txt" in paths
    assert ".git/config.txt" not in paths

    escaped = await _call(
        dispatcher,
        "g3",
        "workspace.glob",
        {"pattern": "../*"},
        read_ctx,
    )
    assert escaped.ok is False
    assert "workspace root" in (escaped.error or "")


async def test_workspace_grep_regex_include_preview_limit_escape(tmp_path: Path) -> None:
    root = tmp_path / "ws"
    root.mkdir()
    (root / "a.txt").write_text("foo12\nbar\n" + "foo" + "x" * 100, encoding="utf-8")
    (root / "b.py").write_text("value = foo34\n", encoding="utf-8")
    (root / ".hidden.txt").write_text("foo56\n", encoding="utf-8")
    (root / ".git").mkdir()
    (root / ".git" / "config.txt").write_text("foo99", encoding="utf-8")
    outside = tmp_path / "outside.txt"
    outside.write_text("foo outside", encoding="utf-8")

    dispatcher, read_ctx, _ = _dispatcher(root, grep_limit=1, grep_preview_bytes=12)
    result = await _call(
        dispatcher,
        "q1",
        "workspace.grep",
        {"pattern": r"foo\d+"},
        read_ctx,
    )
    assert result.ok is True
    assert isinstance(result.output, dict)
    matches = result.output["matches"]
    assert len(matches) == 1
    assert matches[0]["path"] == ".hidden.txt"
    assert matches[0]["line"] == 1
    assert matches[0]["text"] == "foo56"
    assert result.output["total"] == 3
    assert result.output["truncated"] is True

    included = await _call(
        dispatcher,
        "q2",
        "workspace.grep",
        {"pattern": "foo", "include": "*.py", "limit": 10},
        read_ctx,
    )
    assert included.ok is True
    assert [item["path"] for item in included.output["matches"]] == ["b.py"]
    assert ".git/config.txt" not in str(included.output)

    long_match = await _call(
        dispatcher,
        "q3",
        "workspace.grep",
        {"pattern": "foo", "path": "a.txt", "limit": 10},
        read_ctx,
    )
    assert long_match.ok is True
    texts = [item["text"] for item in long_match.output["matches"]]
    assert any(len(text.encode("utf-8")) <= 12 for text in texts)

    invalid = await _call(
        dispatcher,
        "q4",
        "workspace.grep",
        {"pattern": "["},
        read_ctx,
    )
    assert invalid.ok is False

    escaped = await _call(
        dispatcher,
        "q5",
        "workspace.grep",
        {"pattern": "foo", "path": "../outside.txt"},
        read_ctx,
    )
    assert escaped.ok is False
    assert "escapes workspace root" in (escaped.error or "")


async def test_workspace_edit_read_before_write_unique_count_approval_escape(
    tmp_path: Path,
) -> None:
    root = tmp_path / "ws"
    root.mkdir()
    target = root / "notes.txt"
    target.write_text("one two two\n", encoding="utf-8")
    dispatcher, read_ctx, write_ctx = _dispatcher(root)

    no_read = await _call(
        dispatcher,
        "e1",
        "workspace.edit",
        {"path": "notes.txt", "old_string": "one", "new_string": "ONE"},
        write_ctx,
    )
    assert no_read.ok is False
    assert "read" in (no_read.error or "").lower()
    assert target.read_text(encoding="utf-8") == "one two two\n"

    read = await _call(dispatcher, "r1", "workspace.read", {"path": "notes.txt"}, read_ctx)
    assert read.ok is True and read.output == "one two two\n"
    ambiguous = await _call(
        dispatcher,
        "e2",
        "workspace.edit",
        {"path": "notes.txt", "old_string": "two", "new_string": "2"},
        write_ctx,
    )
    assert ambiguous.ok is False
    assert "uniquely" in (ambiguous.error or "")
    assert target.read_text(encoding="utf-8") == "one two two\n"

    counted = await _call(
        dispatcher,
        "e3",
        "workspace.edit",
        {"path": "notes.txt", "old_string": "two", "new_string": "2", "count": 2},
        write_ctx,
    )
    assert counted.ok is True
    assert counted.output["replacements"] == 2
    assert counted.output["version_before"] != counted.output["version_after"]
    assert "2" in counted.output["diff"]
    assert target.read_text(encoding="utf-8") == "one 2 2\n"
    assert list(root.glob(".*.tmp")) == []

    # External change after read is stale.
    target.write_text("one 2 2\nchanged", encoding="utf-8")
    stale = await _call(
        dispatcher,
        "e4",
        "workspace.edit",
        {"path": "notes.txt", "old_string": "changed", "new_string": "new"},
        write_ctx,
    )
    assert stale.ok is False
    assert "stale" in (stale.error or "")

    # Re-read and replace_all.
    await _call(dispatcher, "r2", "workspace.read", {"path": "notes.txt"}, read_ctx)
    replaced = await _call(
        dispatcher,
        "e5",
        "workspace.edit",
        {
            "path": "notes.txt",
            "old_string": "2",
            "new_string": "two",
            "replace_all": True,
        },
        write_ctx,
    )
    assert replaced.ok is True
    assert replaced.output["replacements"] == 2
    assert target.read_text(encoding="utf-8") == "one two two\nchanged"

    # Approval and scope checks.
    no_gate = ToolDispatcher(ToolRegistry(builtins=[WorkspaceTool(root=root)]))
    with pytest.raises(ApprovalRequiredError):
        await no_gate.execute(
            ToolCall(
                id="e6",
                name="workspace.edit",
                arguments={
                    "path": "notes.txt",
                    "old_string": "one",
                    "new_string": "1",
                },
            ),
            write_ctx,
        )
    with pytest.raises(PolicyDeniedError):
        await dispatcher.execute(
            ToolCall(
                id="e7",
                name="workspace.edit",
                arguments={
                    "path": "notes.txt",
                    "old_string": "one",
                    "new_string": "1",
                },
            ),
            read_ctx,
        )
    assert target.read_text(encoding="utf-8") == "one two two\nchanged"

    outside = tmp_path / "escape.txt"
    outside.write_text("outside", encoding="utf-8")
    escaped = await _call(
        dispatcher,
        "e8",
        "workspace.edit",
        {
            "path": "../escape.txt",
            "old_string": "outside",
            "new_string": "nope",
        },
        write_ctx,
    )
    assert escaped.ok is False
    assert "escapes workspace root" in (escaped.error or "")
    assert outside.read_text(encoding="utf-8") == "outside"
