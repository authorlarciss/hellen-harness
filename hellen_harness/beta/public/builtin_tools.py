"""Production builtin tools: archive (read-only) и workspace (files)."""

from __future__ import annotations

import difflib
import fnmatch
import glob
import hashlib
import inspect
import os
import re
import stat
import tempfile
from collections.abc import Mapping
from pathlib import Path
from typing import Any, cast

from hellen_agora.psi.contracts.beta import ArchiveEngine
from hellen_axis.psi.contracts.alpha import (
    Entity,
    EntityId,
    Filter,
    Operator,
    Query,
)
from hellen_storage.psi.contracts.alpha import (
    BlobRef,
    IBlobStore,
    validate_sha256,
)
from hellen_storage.psi.contracts.iota import entity_to_data

from hellen_harness.psi.contracts.alpha import (
    ImageBackend,
    ToolCall,
    ToolContext,
    ToolManifest,
    ToolResult,
    ToolRisk,
    ToolSpec,
)


def _canonical_kinds(engine: ArchiveEngine) -> set[str]:
    return {kind for manifest in engine.types for kind in manifest.canonical_kind_ids}


def _canonical_axes(engine: ArchiveEngine) -> set[str]:
    return {axis for manifest in engine.types for axis in manifest.canonical_axis_ids}


def _validate_kind(engine: ArchiveEngine, kind: object) -> str:
    if not isinstance(kind, str) or not kind.strip():
        raise ValueError("archive kind must be a non-empty canonical id")
    if kind not in _canonical_kinds(engine):
        raise ValueError(f"archive kind {kind!r} is not canonical/declared")
    return kind


def _validate_axis(engine: ArchiveEngine, axis: object) -> str:
    if not isinstance(axis, str) or not axis.strip():
        raise ValueError("archive axis must be a non-empty canonical id")
    if axis != "kind" and axis not in _canonical_axes(engine):
        raise ValueError(f"archive axis {axis!r} is not canonical/declared")
    return axis


def _positive_window(arguments: Mapping[str, Any]) -> tuple[int | None, int]:
    raw_limit = arguments.get("limit")
    limit = None
    if raw_limit is not None:
        if isinstance(raw_limit, bool) or not isinstance(raw_limit, int) or raw_limit < 1:
            raise ValueError("archive limit must be a positive integer or None")
        limit = raw_limit
    raw_offset = arguments.get("offset", 0)
    if isinstance(raw_offset, bool) or not isinstance(raw_offset, int) or raw_offset < 0:
        raise ValueError("archive offset must be a non-negative integer")
    return limit, raw_offset


def _filter_from_spec(engine: ArchiveEngine, raw: Mapping[str, Any]) -> Filter:
    axis = _validate_axis(engine, raw.get("axis"))
    op_raw = raw.get("op")
    values_raw = raw.get("values")
    if values_raw is None:
        single = raw.get("value")
        values_raw = () if single is None else (single,)
    if isinstance(values_raw, (str, int, float)):
        values: tuple[str | int | float, ...] = (values_raw,)
    elif isinstance(values_raw, (list, tuple)):
        values = tuple(
            value
            for value in values_raw
            if isinstance(value, (str, int, float)) and not isinstance(value, bool)
        )
        if len(values) != len(values_raw):
            raise ValueError("archive filter values must be strings/numbers")
    else:
        raise ValueError("archive filter values must be a scalar or sequence")

    if op_raw is None:
        op = Operator.ANY_OF if values and isinstance(values[0], str) else Operator.EQ
    else:
        try:
            op = Operator(str(op_raw))
        except ValueError as error:
            raise ValueError(f"unknown archive filter operator {op_raw!r}") from error
    return Filter(axis=axis, op=op, values=values)


def _entity_out(entity: Entity) -> dict[str, Any]:
    return entity_to_data(entity)


class ArchiveTool:
    """Read-only archive tool: get/list/search через ArchiveEngine."""

    manifest = ToolManifest(
        name="archive",
        description="Read-only get/list/search over ArchiveEngine canonical objects",
        input_schema={
            "type": "object",
            "properties": {
                "op": {"type": "string", "enum": ["get", "list", "search"]},
                "operation": {"type": "string", "enum": ["get", "list", "search"]},
                "id": {"type": "string"},
                "kind": {"type": "string"},
                "axis": {"type": "string"},
                "op_filter": {"type": "string"},
                "value": {},
                "values": {"type": "array"},
                "filters": {"type": "array"},
                "limit": {"type": "integer", "minimum": 1},
                "offset": {"type": "integer", "minimum": 0},
                "include_deleted": {"type": "boolean"},
            },
        },
        risk=ToolRisk.READ,
        requires_approval=False,
        scopes=("archive.read",),
        idempotent=True,
    )

    def __init__(self, engine: ArchiveEngine | None = None) -> None:
        self._engine = engine

    async def call(self, arguments: dict[str, Any], context: ToolContext) -> ToolResult:
        engine = self._engine or context.metadata.get("archive_engine")
        if not isinstance(engine, ArchiveEngine):
            raise ValueError("archive tool requires ArchiveEngine via constructor/context")
        op = arguments.get("op") or arguments.get("operation")
        if op == "get":
            return await self._get(engine, arguments)
        if op == "list":
            return await self._list(engine, arguments)
        if op == "search":
            return await self._search(engine, arguments)
        raise ValueError("archive op must be get, list or search")

    async def _get(self, engine: ArchiveEngine, arguments: Mapping[str, Any]) -> ToolResult:
        raw_id = arguments.get("id")
        if not isinstance(raw_id, str) or not raw_id.strip():
            raise ValueError("archive get requires non-empty id")
        entity = await engine.get(EntityId(raw_id))
        if entity is None:
            return ToolResult(ok=False, error=f"archive entity {raw_id!r} not found")
        return ToolResult(ok=True, output=_entity_out(entity))

    async def _list(self, engine: ArchiveEngine, arguments: Mapping[str, Any]) -> ToolResult:
        raw_kind = arguments.get("kind")
        kind = _validate_kind(engine, raw_kind) if raw_kind is not None else None
        include_deleted = bool(arguments.get("include_deleted", False))
        limit, offset = _positive_window(arguments)
        entities = list(await engine.list(include_deleted=include_deleted))
        if kind is not None:
            entities = [entity for entity in entities if str(entity.kind) == kind]
        total = len(entities)
        page = entities[offset:] if limit is None else entities[offset : offset + limit]
        return ToolResult(
            ok=True,
            output={
                "entities": [_entity_out(entity) for entity in page],
                "ids": [str(entity.id) for entity in page],
                "count": len(page),
                "total": total,
            },
        )

    async def _search(self, engine: ArchiveEngine, arguments: Mapping[str, Any]) -> ToolResult:
        raw_kind = arguments.get("kind")
        filters: list[Filter] = []
        if raw_kind is not None:
            filters.append(
                Filter(
                    axis="kind",
                    op=Operator.ANY_OF,
                    values=(_validate_kind(engine, raw_kind),),
                )
            )
        raw_filters = arguments.get("filters")
        if raw_filters is not None:
            if not isinstance(raw_filters, list) or not all(
                isinstance(item, Mapping) for item in raw_filters
            ):
                raise ValueError("archive filters must be a list of objects")
            filters.extend(
                _filter_from_spec(engine, cast(Mapping[str, Any], item)) for item in raw_filters
            )
        elif arguments.get("axis") is not None:
            single = dict(arguments)
            # Explicit filter operator key is accepted as `filter_op`/`operator`.
            if "op_filter" in single:
                single["op"] = single["op_filter"]
            elif "operator" in single:
                single["op"] = single["operator"]
            else:
                single.pop("op", None)
            filters.append(_filter_from_spec(engine, single))
        limit, offset = _positive_window(arguments)
        result = await engine.query(Query(all=tuple(filters), limit=limit, offset=offset))
        entities = list(await engine.fetch_many(result.ids))
        return ToolResult(
            ok=True,
            output={
                "entities": [_entity_out(entity) for entity in entities],
                "ids": [str(entity.id) for entity in entities],
                "count": len(entities),
                "total": result.total,
            },
        )


class WorkspaceTool:
    """File tools внутри разрешённого root/cwd.

    Инструменты:
    - `workspace.read` (scope workspace.read);
    - `workspace.list` (scope workspace.read);
    - `workspace.glob` (scope workspace.read);
    - `workspace.grep` (scope workspace.read; Python regex);
    - `workspace.write` (scope workspace.write, risk write, approval required);
    - `workspace.edit` (scope workspace.write, risk write, approval required,
      read-before-write, literal old/new).
    """

    manifest = ToolManifest(
        name="workspace",
        description="Read, search, edit and write files within workspace root/cwd",
        tools=(
            ToolSpec(
                name="workspace.read",
                description="Read a UTF-8 text file inside workspace root",
                input_schema={
                    "type": "object",
                    "properties": {"path": {"type": "string"}},
                    "required": ["path"],
                },
                risk=ToolRisk.READ,
                requires_approval=False,
                scopes=("workspace.read",),
                idempotent=True,
            ),
            ToolSpec(
                name="workspace.write",
                description="Write a UTF-8 text file inside workspace root",
                input_schema={
                    "type": "object",
                    "properties": {
                        "path": {"type": "string"},
                        "content": {"type": "string"},
                    },
                    "required": ["path", "content"],
                },
                risk=ToolRisk.WRITE,
                requires_approval=True,
                scopes=("workspace.write",),
            ),
            ToolSpec(
                name="workspace.list",
                description="List directory entries inside workspace root",
                input_schema={
                    "type": "object",
                    "properties": {
                        "path": {"type": "string"},
                        "limit": {"type": "integer", "minimum": 1},
                    },
                    "required": [],
                },
                risk=ToolRisk.READ,
                requires_approval=False,
                scopes=("workspace.read",),
                idempotent=True,
            ),
            ToolSpec(
                name="workspace.glob",
                description=(
                    "Find workspace files by glob pattern (hidden included, "
                    "VCS metadata excluded, sorted by mtime)"
                ),
                input_schema={
                    "type": "object",
                    "properties": {
                        "pattern": {"type": "string"},
                        "path": {"type": "string"},
                        "limit": {"type": "integer", "minimum": 1},
                    },
                    "required": ["pattern"],
                },
                risk=ToolRisk.READ,
                requires_approval=False,
                scopes=("workspace.read",),
                idempotent=True,
            ),
            ToolSpec(
                name="workspace.grep",
                description=(
                    "Search workspace files by Python regular expression "
                    "(regex, not literal); hidden included, VCS metadata excluded"
                ),
                input_schema={
                    "type": "object",
                    "properties": {
                        "pattern": {"type": "string"},
                        "path": {"type": "string"},
                        "include": {"type": "string"},
                        "limit": {"type": "integer", "minimum": 1},
                    },
                    "required": ["pattern"],
                },
                risk=ToolRisk.READ,
                requires_approval=False,
                scopes=("workspace.read",),
                idempotent=True,
            ),
            ToolSpec(
                name="workspace.edit",
                description=(
                    "Edit a workspace file with literal old/new replacement "
                    "(requires prior read; unique match unless replace_all/count)"
                ),
                input_schema={
                    "type": "object",
                    "properties": {
                        "path": {"type": "string"},
                        "old_string": {"type": "string", "minLength": 1},
                        "new_string": {"type": "string"},
                        "replace_all": {"type": "boolean", "default": False},
                        "count": {"type": "integer", "minimum": 1},
                    },
                    "required": ["path", "old_string", "new_string"],
                },
                risk=ToolRisk.WRITE,
                requires_approval=True,
                scopes=("workspace.write",),
            ),
        ),
    )

    def __init__(
        self,
        root: Path | str | None = None,
        *,
        list_limit: int = 200,
        glob_limit: int = 100,
        grep_limit: int = 250,
        grep_preview_bytes: int = 2000,
    ) -> None:
        self._root = Path(root) if root is not None else None
        for name, value in (
            ("list_limit", list_limit),
            ("glob_limit", glob_limit),
            ("grep_limit", grep_limit),
            ("grep_preview_bytes", grep_preview_bytes),
        ):
            if isinstance(value, bool) or not isinstance(value, int) or value < 1:
                raise ValueError(f"workspace {name} must be a positive integer")
        self._list_limit = list_limit
        self._glob_limit = glob_limit
        self._grep_limit = grep_limit
        self._grep_preview_bytes = grep_preview_bytes
        self._observed: dict[Path, str] = {}

    async def call(self, call: ToolCall, context: ToolContext) -> ToolResult:
        if call.name == "workspace.read":
            path = self._resolve(call.arguments, context)
            data = path.read_bytes()
            text = data.decode("utf-8")
            self._observed[path] = _bytes_version(data)
            return ToolResult(ok=True, output=text)
        if call.name == "workspace.write":
            path = self._resolve(call.arguments, context)
            content = call.arguments.get("content")
            if not isinstance(content, str):
                raise ValueError("workspace.write requires string content")
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_text(content, encoding="utf-8")
            return ToolResult(
                ok=True,
                output={"path": str(path), "bytes": len(content.encode("utf-8"))},
            )
        if call.name == "workspace.list":
            return self._list(call.arguments, context)
        if call.name == "workspace.glob":
            return self._glob(call.arguments, context)
        if call.name == "workspace.grep":
            return self._grep(call.arguments, context)
        if call.name == "workspace.edit":
            return self._edit(call.arguments, context)
        raise ValueError(f"unknown workspace tool {call.name!r}")

    def _list(self, arguments: Mapping[str, Any], context: ToolContext) -> ToolResult:
        root, path = self._resolve_with_root(arguments, context, default=".")
        if not path.exists():
            raise ValueError(f"workspace.list path {str(path)!r} not found")
        if not path.is_dir():
            raise ValueError(f"workspace.list path {str(path)!r} is not a directory")
        entries = sorted(path.iterdir(), key=lambda item: item.name)
        limit = self._limit(arguments, self._list_limit)
        selected = entries[:limit]
        return ToolResult(
            ok=True,
            output={
                "path": _relative_posix(root, path),
                "entries": [
                    {
                        "name": item.name,
                        "path": _relative_posix(root, item),
                        "kind": (
                            "symlink" if item.is_symlink() else "dir" if item.is_dir() else "file"
                        ),
                        "size": (
                            item.stat().st_size
                            if item.is_file() and not item.is_symlink()
                            else None
                        ),
                    }
                    for item in selected
                ],
                "total": len(entries),
                "limit": limit,
                "truncated": len(entries) > len(selected),
            },
        )

    def _glob(self, arguments: Mapping[str, Any], context: ToolContext) -> ToolResult:
        pattern = arguments.get("pattern")
        if not isinstance(pattern, str) or not pattern.strip():
            raise ValueError("workspace.glob requires non-empty pattern")
        if _pattern_is_absolute(pattern) or ".." in Path(pattern).parts:
            raise PermissionError("workspace.glob pattern must stay inside workspace root")
        root, base = self._resolve_with_root(arguments, context, default=".")
        if not base.exists() or not base.is_dir():
            raise ValueError("workspace.glob path must be an existing directory")
        try:
            raw_matches = glob.glob(pattern, root_dir=base, recursive=True, include_hidden=True)
        except (OSError, re.error) as error:
            raise ValueError(f"invalid glob pattern {pattern!r}: {error}") from error
        matches: list[tuple[float, str, Path]] = []
        for raw in raw_matches:
            candidate = (base / raw).resolve()
            if candidate != root and root not in candidate.parents:
                raise PermissionError(f"glob match {raw!r} escapes workspace root {root}")
            rel_to_root = _relative_posix(root, candidate)
            if _is_vcs_path(rel_to_root):
                continue
            if not candidate.exists():
                continue
            mtime = candidate.stat().st_mtime
            matches.append((mtime, rel_to_root, candidate))
        matches.sort(key=lambda item: (-item[0], item[1]))
        limit = self._limit(arguments, self._glob_limit)
        selected = matches[:limit]
        paths = [item[1] for item in selected]
        return ToolResult(
            ok=True,
            output={
                "pattern": pattern,
                "path": _relative_posix(root, base),
                "paths": paths,
                "matches": [
                    {
                        "path": rel,
                        "kind": "dir" if candidate.is_dir() else "file",
                        "mtime": mtime,
                    }
                    for mtime, rel, candidate in selected
                ],
                "total": len(matches),
                "limit": limit,
                "truncated": len(matches) > len(selected),
            },
        )

    def _grep(self, arguments: Mapping[str, Any], context: ToolContext) -> ToolResult:
        pattern = arguments.get("pattern")
        if not isinstance(pattern, str) or not pattern:
            raise ValueError("workspace.grep requires non-empty regex pattern")
        try:
            regex = re.compile(pattern)
        except re.error as error:
            raise ValueError(f"invalid regex pattern {pattern!r}: {error}") from error
        include = arguments.get("include")
        if include is not None and (not isinstance(include, str) or not include.strip()):
            raise ValueError("workspace.grep include must be a non-empty string or None")
        root, target = self._resolve_with_root(arguments, context, default=".")
        files = self._grep_files(root, target)
        limit = self._limit(arguments, self._grep_limit)
        matches: list[dict[str, Any]] = []
        total = 0
        for path in files:
            rel = _relative_posix(root, path)
            if include is not None and not _matches_include(rel, path.name, include):
                continue
            try:
                raw = path.read_bytes()
                if b"\x00" in raw:
                    continue
                text = raw.decode("utf-8")
            except (OSError, UnicodeDecodeError):
                continue
            for line_no, line in enumerate(text.splitlines(), start=1):
                if regex.search(line) is None:
                    continue
                total += 1
                if len(matches) < limit:
                    matches.append(
                        {
                            "path": rel,
                            "line": line_no,
                            "text": _preview_text(line, self._grep_preview_bytes),
                        }
                    )
        return ToolResult(
            ok=True,
            output={
                "pattern": pattern,
                "path": _relative_posix(root, target),
                "include": include,
                "matches": matches,
                "total": total,
                "limit": limit,
                "truncated": total > len(matches),
            },
        )

    def _grep_files(self, root: Path, target: Path) -> list[Path]:
        if target.is_file():
            resolved = target.resolve()
            if resolved != root and root not in resolved.parents:
                raise PermissionError(f"grep path escapes workspace root {root}")
            return [resolved]
        if not target.is_dir():
            raise ValueError(f"workspace.grep path {str(target)!r} not found")
        files: list[Path] = []
        for dirpath, dirnames, filenames in os.walk(target, followlinks=False):
            dirnames[:] = sorted(name for name in dirnames if name not in {".git", ".hg", ".svn"})
            for filename in sorted(filenames):
                path = Path(dirpath) / filename
                resolved = path.resolve()
                if resolved != root and root not in resolved.parents:
                    continue
                if _is_vcs_path(_relative_posix(root, resolved)):
                    continue
                files.append(resolved)
        return files

    def _edit(self, arguments: Mapping[str, Any], context: ToolContext) -> ToolResult:
        path = self._resolve(arguments, context)
        old_string = arguments.get("old_string")
        new_string = arguments.get("new_string")
        if not isinstance(old_string, str) or not old_string:
            raise ValueError("workspace.edit requires non-empty old_string")
        if not isinstance(new_string, str):
            raise ValueError("workspace.edit requires string new_string")
        replace_all = arguments.get("replace_all", False)
        if not isinstance(replace_all, bool):
            raise ValueError("workspace.edit replace_all must be bool")
        count = arguments.get("count")
        if count is not None:
            if isinstance(count, bool) or not isinstance(count, int) or count < 1:
                raise ValueError("workspace.edit count must be a positive integer or None")
            if replace_all:
                raise ValueError("workspace.edit accepts replace_all or count, not both")
        if not path.exists() or not path.is_file():
            raise ValueError(f"workspace.edit path {str(path)!r} not found")
        observed = self._observed.get(path)
        if observed is None:
            raise PermissionError(
                "workspace.edit requires prior workspace.read (read-before-write)"
            )
        raw_before = path.read_bytes()
        version_before = _bytes_version(raw_before)
        if version_before != observed:
            raise ValueError("workspace.edit file changed since last read (stale version)")
        try:
            text = raw_before.decode("utf-8")
        except UnicodeDecodeError as error:
            raise ValueError("workspace.edit requires UTF-8 text file") from error
        occurrences = text.count(old_string)
        if occurrences == 0:
            raise ValueError("workspace.edit old_string not found")
        if replace_all:
            replacements = occurrences
            updated = text.replace(old_string, new_string)
        elif count is not None:
            if count > occurrences:
                raise ValueError(f"workspace.edit count {count} exceeds occurrences {occurrences}")
            replacements = count
            updated = text.replace(old_string, new_string, count)
        else:
            if occurrences != 1:
                raise ValueError(
                    f"workspace.edit old_string must match uniquely (found {occurrences})"
                )
            replacements = 1
            updated = text.replace(old_string, new_string, 1)
        new_raw = updated.encode("utf-8")
        _atomic_write(path, new_raw)
        version_after = _bytes_version(new_raw)
        self._observed[path] = version_after
        diff = "".join(
            difflib.unified_diff(
                text.splitlines(keepends=True),
                updated.splitlines(keepends=True),
                fromfile=str(path),
                tofile=str(path),
            )
        )
        return ToolResult(
            ok=True,
            output={
                "path": str(path),
                "changed": updated != text,
                "replacements": replacements,
                "diff": diff,
                "version_before": version_before,
                "version_after": version_after,
            },
        )

    def _resolve(self, arguments: Mapping[str, Any], context: ToolContext) -> Path:
        _, path = self._resolve_with_root(arguments, context)
        return path

    def _resolve_with_root(
        self,
        arguments: Mapping[str, Any],
        context: ToolContext,
        *,
        default: str | None = None,
    ) -> tuple[Path, Path]:
        root_raw: Path | str | None = self._root
        if root_raw is None:
            root_raw = context.metadata.get("workspace_root") or context.cwd
        if root_raw is None or not str(root_raw).strip():
            raise ValueError("workspace tool requires root constructor or ToolContext cwd")
        root = Path(root_raw).expanduser().resolve()
        raw_path = arguments.get("path", default)
        if not isinstance(raw_path, str) or not raw_path.strip():
            raise ValueError("workspace operation requires non-empty path")
        candidate = Path(raw_path)
        if not candidate.is_absolute():
            candidate = root / candidate
        resolved = candidate.resolve()
        if resolved != root and root not in resolved.parents:
            raise PermissionError(f"path {raw_path!r} escapes workspace root {root}")
        return root, resolved

    def _limit(self, arguments: Mapping[str, Any], default: int) -> int:
        raw = arguments.get("limit")
        if raw is None:
            return default
        if isinstance(raw, bool) or not isinstance(raw, int) or raw < 1:
            raise ValueError("workspace limit must be a positive integer or None")
        return min(raw, default)


def _pattern_is_absolute(pattern: str) -> bool:
    return Path(pattern).is_absolute() or pattern.startswith(("\\", "/"))


def _bytes_version(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def _relative_posix(root: Path, path: Path) -> str:
    try:
        rel = path.relative_to(root)
    except ValueError:
        return str(path)
    return "." if str(rel) == "." else rel.as_posix()


def _is_vcs_path(relative: str) -> bool:
    parts = Path(relative).parts
    return any(part in {".git", ".hg", ".svn"} for part in parts)


def _matches_include(relative: str, name: str, include: str) -> bool:
    return fnmatch.fnmatchcase(relative, include) or fnmatch.fnmatchcase(name, include)


def _preview_text(text: str, max_bytes: int) -> str:
    raw = text.encode("utf-8")
    if len(raw) <= max_bytes:
        return text
    return raw[:max_bytes].decode("utf-8", "ignore")


def _atomic_write(path: Path, data: bytes) -> None:
    mode = stat.S_IMODE(path.stat().st_mode) if path.exists() else None
    fd, temp_name = tempfile.mkstemp(
        prefix=f".{path.name}.",
        suffix=".tmp",
        dir=str(path.parent),
    )
    temp_path = Path(temp_name)
    try:
        with os.fdopen(fd, "wb") as handle:
            handle.write(data)
            handle.flush()
            os.fsync(handle.fileno())
        if mode is not None:
            os.chmod(temp_path, mode)
        os.replace(temp_path, path)
    except BaseException:
        temp_path.unlink(missing_ok=True)
        raise


__all__ = ["ArchiveTool", "ImageEditTool", "WorkspaceTool"]


class ImageEditTool:
    """Local image.edit tool поверх ImageBackend + IBlobStore.

    Принимает init как `blob://sha256` или BlobRef, проверяет наличие и
    integrity входного blob, результат пишет в blob store и возвращает
    BlobRef JSON с `uri: blob://...` (без base64).
    """

    manifest = ToolManifest(
        name="image.edit",
        description="Edit an image blob through a local ImageBackend",
        input_schema={
            "type": "object",
            "properties": {
                "init": {
                    "description": "blob://sha256 or BlobRef object",
                    "anyOf": [
                        {"type": "string"},
                        {"type": "object"},
                    ],
                },
                "prompt": {"type": "string"},
                "denoise": {"type": "number", "minimum": 0, "maximum": 1},
                "steps": {"type": "integer", "minimum": 1},
                "seed": {"type": "integer"},
            },
            "required": ["init", "prompt"],
        },
        risk=ToolRisk.EXECUTE,
        requires_approval=True,
        scopes=("image.edit",),
    )

    def __init__(
        self,
        blob_store: IBlobStore,
        backend: ImageBackend | None = None,
        *,
        image_backend: ImageBackend | None = None,
    ) -> None:
        if backend is not None and image_backend is not None:
            raise ValueError("pass backend or image_backend, not both")
        resolved = backend if backend is not None else image_backend
        if resolved is None:
            raise ValueError("ImageEditTool requires ImageBackend")
        if not all(
            callable(getattr(blob_store, method, None)) for method in ("stat", "get", "put")
        ):
            raise ValueError("ImageEditTool requires IBlobStore-compatible store")
        self._blob_store = blob_store
        self._backend = resolved

    async def call(self, arguments: dict[str, Any], context: ToolContext) -> ToolResult:
        init_raw = arguments.get("init")
        prompt = arguments.get("prompt")
        if not isinstance(prompt, str) or not prompt.strip():
            raise ValueError("image.edit requires non-empty prompt")
        params = self._params(arguments)
        init_ref, init_bytes = await self._init_blob(init_raw)
        raw: Any = self._backend.edit(
            init_bytes,
            init_ref.media_type,
            prompt,
            params,
        )
        if inspect.isawaitable(raw):
            raw = await raw
        output_bytes, output_media_type = _unpack_image_result(raw)
        if not isinstance(output_bytes, (bytes, bytearray, memoryview)):
            raise ValueError("image backend must return bytes")
        if not isinstance(output_media_type, str) or not output_media_type.strip():
            raise ValueError("image backend must return media_type")
        out_bytes = bytes(output_bytes)
        out_ref = await self._blob_store.put(out_bytes, output_media_type)
        return ToolResult(
            ok=True,
            output={
                "blob_ref": {
                    "sha256": out_ref.sha256,
                    "media_type": out_ref.media_type,
                    "size": out_ref.size,
                },
                "sha256": out_ref.sha256,
                "media_type": out_ref.media_type,
                "size": out_ref.size,
                "content_hash": out_ref.content_hash,
                "uri": f"blob://{out_ref.sha256}",
            },
        )

    def _params(self, arguments: Mapping[str, Any]) -> dict[str, Any]:
        params: dict[str, Any] = {}
        denoise = arguments.get("denoise")
        if denoise is not None:
            if isinstance(denoise, bool) or not isinstance(denoise, (int, float)):
                raise ValueError("image.edit denoise must be a number")
            if not 0.0 <= float(denoise) <= 1.0:
                raise ValueError("image.edit denoise must be between 0 and 1")
            params["denoise"] = float(denoise)
        steps = arguments.get("steps")
        if steps is not None:
            if isinstance(steps, bool) or not isinstance(steps, int) or steps < 1:
                raise ValueError("image.edit steps must be a positive integer")
            params["steps"] = steps
        seed = arguments.get("seed")
        if seed is not None:
            if isinstance(seed, bool) or not isinstance(seed, int):
                raise ValueError("image.edit seed must be an integer")
            params["seed"] = seed
        return params

    async def _init_blob(self, raw: Any) -> tuple[BlobRef, bytes]:
        supplied: BlobRef | None = None
        sha256: str | None = None
        if isinstance(raw, BlobRef):
            supplied = raw
            sha256 = raw.sha256
        elif isinstance(raw, str):
            if not raw.startswith("blob://"):
                raise ValueError("image.edit init must be blob://sha256 or BlobRef")
            sha256 = raw[len("blob://") :].strip("/")
            validate_sha256(sha256)
        elif isinstance(raw, Mapping):
            nested = raw.get("blob_ref")
            if isinstance(nested, Mapping):
                raw = nested
            if not isinstance(raw, Mapping):
                raise ValueError("image.edit init must be blob://sha256 or BlobRef")
            raw_sha = raw.get("sha256")
            if not isinstance(raw_sha, str):
                raise ValueError("image.edit init object requires sha256")
            validate_sha256(raw_sha)
            sha256 = raw_sha
            if raw.get("media_type") is not None and raw.get("size") is not None:
                supplied = BlobRef(
                    sha256=raw_sha,
                    media_type=str(raw["media_type"]),
                    size=int(raw["size"]),
                )
        else:
            raise ValueError("image.edit init must be blob://sha256 or BlobRef")
        if sha256 is None:
            raise ValueError("image.edit init sha256 is missing")
        stat = await self._blob_store.stat(sha256)
        if stat is None:
            raise ValueError(f"image.edit init blob {sha256!r} not found")
        if supplied is not None and (
            supplied.sha256 != stat.sha256
            or supplied.media_type != stat.media_type
            or supplied.size != stat.size
        ):
            raise ValueError("image.edit init BlobRef does not match stored blob metadata")
        data = await self._blob_store.get(sha256)
        if data is None:
            raise ValueError(f"image.edit init blob {sha256!r} has no bytes")
        payload = bytes(data)
        if hashlib.sha256(payload).hexdigest() != sha256:
            raise ValueError("image.edit init blob integrity check failed")
        if len(payload) != stat.size:
            raise ValueError("image.edit init blob size mismatch")
        return stat, payload


def _unpack_image_result(raw: Any) -> tuple[Any, Any]:
    if isinstance(raw, tuple | list) and len(raw) == 2:
        return raw[0], raw[1]
    data = getattr(raw, "data", None)
    media_type = getattr(raw, "media_type", None)
    if data is not None and media_type is not None:
        return data, media_type
    raise ValueError("image backend must return (bytes, media_type)")
