"""Production builtin tools: archive (read-only) и workspace (files)."""

from __future__ import annotations

import difflib
import fnmatch
import glob
import hashlib
import inspect
import math
import os
import re
import stat
import tempfile
from collections.abc import Callable, Mapping
from dataclasses import dataclass, field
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

from hellen_harness.beta.public.browser import BrowserTool as BrowserTool
from hellen_harness.beta.public.sandbox import (
    DEFAULT_MAX_OUTPUT_BYTES,
    DEFAULT_RLIMITS,
    DEFAULT_SANDBOX_TIMEOUT_S,
    MAX_STDIN_BYTES,
    BwrapSandbox,
    SandboxBackend,
    SandboxCommand,
    SandboxDangerFullAccessError,
    SandboxMode,
    SandboxResult,
    SandboxRlimits,
    SandboxUnavailableError,
    coerce_sandbox_mode,
    context_allows_danger_full_access,
    minimal_sandbox_env,
    resolve_sandbox_mode,
    validate_sandbox_stdin,
)
from hellen_harness.beta.public.web_tools import WebFetchPolicy as WebFetchPolicy
from hellen_harness.beta.public.web_tools import WebFetchTool as WebFetchTool
from hellen_harness.beta.public.web_tools import WebSearchTool as WebSearchTool
from hellen_harness.psi.contracts.alpha import (
    ImageBackend,
    ToolCall,
    ToolContext,
    ToolManifest,
    ToolResult,
    ToolResultStatus,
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


@dataclass(frozen=True, slots=True)
class WorkspaceObservation:
    """Наблюдение файла: canonical path + content version + stat metadata."""

    path: str
    version: str
    size: int | None = None
    mode: int | None = None
    mtime_ns: int | None = None
    realpath: str | None = None

    @property
    def canonical_path(self) -> str:
        return self.path


class WorkspaceObservationStore:
    """Shared/injectable in-memory store наблюдений workspace.

    Ключ — canonical resolved path; значение — version (content hash) и
    stat metadata. По умолчанию WorkspaceTool использует общий in-memory
    store, но тесты/интеграции могут инжектировать отдельный экземпляр.
    """

    def __init__(self) -> None:
        self._observations: dict[str, WorkspaceObservation] = {}

    @staticmethod
    def canonical_path(path: Path | str) -> str:
        return str(Path(path).expanduser().resolve())

    def observe(
        self,
        path: Path | str,
        version: str,
        *,
        size: int | None = None,
        mode: int | None = None,
        mtime_ns: int | None = None,
        realpath: str | None = None,
    ) -> WorkspaceObservation:
        if not isinstance(version, str) or not version:
            raise ValueError("workspace observation version must be a non-empty string")
        canonical = self.canonical_path(path)
        observation = WorkspaceObservation(
            path=canonical,
            version=version,
            size=size,
            mode=mode,
            mtime_ns=mtime_ns,
            realpath=realpath if realpath is not None else canonical,
        )
        self._observations[canonical] = observation
        return observation

    def record(self, path: Path | str, version: str, **kwargs: Any) -> WorkspaceObservation:
        return self.observe(path, version, **kwargs)

    def register(self, path: Path | str, version: str, **kwargs: Any) -> WorkspaceObservation:
        return self.observe(path, version, **kwargs)

    def observe_bytes(
        self,
        path: Path | str,
        data: bytes,
        *,
        mode: int | None = None,
        mtime_ns: int | None = None,
        realpath: str | None = None,
    ) -> WorkspaceObservation:
        return self.observe(
            path,
            _bytes_version(data),
            size=len(data),
            mode=mode,
            mtime_ns=mtime_ns,
            realpath=realpath,
        )

    def observe_file(
        self,
        path: Path | str,
        *,
        data: bytes | None = None,
    ) -> WorkspaceObservation:
        canonical = Path(path).expanduser().resolve()
        raw = canonical.read_bytes() if data is None else data
        st = canonical.stat()
        return self.observe_bytes(
            canonical,
            raw,
            mode=stat.S_IMODE(st.st_mode),
            mtime_ns=st.st_mtime_ns,
            realpath=str(canonical),
        )

    def stat(self, path: Path | str, **kwargs: Any) -> WorkspaceObservation:
        return self.observe_file(path, **kwargs)

    def observe_stat(self, path: Path | str, **kwargs: Any) -> WorkspaceObservation:
        return self.observe_file(path, **kwargs)

    def set(self, path: Path | str, version: str, **kwargs: Any) -> WorkspaceObservation:
        return self.observe(path, version, **kwargs)

    def get(self, path: Path | str) -> WorkspaceObservation | None:
        return self._observations.get(self.canonical_path(path))

    def version(self, path: Path | str) -> str | None:
        observation = self.get(path)
        return observation.version if observation is not None else None

    def get_version(self, path: Path | str) -> str | None:
        return self.version(path)

    def has(self, path: Path | str) -> bool:
        return self.get(path) is not None

    def check(
        self,
        path: Path | str,
        version: str | None = None,
    ) -> WorkspaceObservation | None:
        observation = self.get(path)
        if observation is None:
            return None
        if version is not None and observation.version != version:
            return None
        return observation

    def matches(self, path: Path | str, version: str) -> bool:
        return self.check(path, version) is not None

    def remove(self, path: Path | str) -> WorkspaceObservation | None:
        return self._observations.pop(self.canonical_path(path), None)

    def pop(self, path: Path | str) -> WorkspaceObservation | None:
        return self.remove(path)

    def invalidate(self, path: Path | str) -> WorkspaceObservation | None:
        return self.remove(path)

    def clear(self) -> None:
        self._observations.clear()

    @property
    def observations(self) -> dict[str, WorkspaceObservation]:
        return dict(self._observations)

    @property
    def entries(self) -> dict[str, WorkspaceObservation]:
        return self.observations

    def __contains__(self, path: object) -> bool:
        if isinstance(path, (str, Path)):
            return self.canonical_path(path) in self._observations
        return False

    def __len__(self) -> int:
        return len(self._observations)


DEFAULT_WORKSPACE_OBSERVATION_STORE = WorkspaceObservationStore()
default_workspace_observation_store = DEFAULT_WORKSPACE_OBSERVATION_STORE


class WorkspaceTool:
    """File tools внутри разрешённого root/cwd.

    Инструменты:
    - `workspace.read` (scope workspace.read);
    - `workspace.list` (scope workspace.read);
    - `workspace.glob` (scope workspace.read);
    - `workspace.grep` (scope workspace.read; Python regex);
    - `workspace.write` (scope workspace.write, risk write, approval required);
    - `workspace.edit` (scope workspace.write, risk write, approval required,
      read-before-write, literal old/new);
    - `workspace.apply_patch` (scope workspace.write; add/update/delete/move,
      observation required for update/delete/move).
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
            ToolSpec(
                name="workspace.apply_patch",
                description=(
                    "Apply a Codex/DSH Begin Patch block (Add/Update/Delete/Move "
                    "files with literal hunks; validated before any write)"
                ),
                input_schema={
                    "type": "object",
                    "properties": {"input": {"type": "string"}},
                    "required": ["input"],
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
        observation_store: WorkspaceObservationStore | None = None,
        observations: WorkspaceObservationStore | None = None,
        store: WorkspaceObservationStore | None = None,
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
        provided_stores = [
            item for item in (observation_store, observations, store) if item is not None
        ]
        if len(provided_stores) > 1:
            raise ValueError("pass observation_store/observations/store, not multiple stores")
        resolved_store = (
            provided_stores[0] if provided_stores else DEFAULT_WORKSPACE_OBSERVATION_STORE
        )
        if not isinstance(resolved_store, WorkspaceObservationStore):
            raise ValueError("workspace observation_store must be WorkspaceObservationStore")
        self._observation_store = resolved_store

    @property
    def observation_store(self) -> WorkspaceObservationStore:
        return self._observation_store

    @property
    def observations(self) -> WorkspaceObservationStore:
        return self._observation_store

    async def call(self, call: ToolCall, context: ToolContext) -> ToolResult:
        if call.name == "workspace.read":
            path = self._resolve(call.arguments, context)
            data = path.read_bytes()
            text = data.decode("utf-8")
            self._observe_bytes(path, data)
            return ToolResult(ok=True, output=text)
        if call.name == "workspace.write":
            return self._write(call.arguments, context)
        if call.name == "workspace.stat":
            return self._stat(call.arguments, context)
        if call.name == "workspace.delete":
            return self._delete(call.arguments, context)
        if call.name == "workspace.move":
            return self._move(call.arguments, context)
        if call.name == "workspace.list":
            return self._list(call.arguments, context)
        if call.name == "workspace.glob":
            return self._glob(call.arguments, context)
        if call.name == "workspace.grep":
            return self._grep(call.arguments, context)
        if call.name == "workspace.edit":
            return self._edit(call.arguments, context)
        if call.name == "workspace.apply_patch":
            return self._apply_patch(call.arguments, context)
        raise ValueError(f"unknown workspace tool {call.name!r}")

    def _observe_bytes(
        self,
        path: Path,
        data: bytes,
        *,
        canonical: Path | None = None,
    ) -> WorkspaceObservation:
        target = canonical if canonical is not None else path.resolve()
        st = target.stat() if target.exists() else None
        return self._observation_store.observe_bytes(
            target,
            data,
            mode=stat.S_IMODE(st.st_mode) if st is not None else None,
            mtime_ns=st.st_mtime_ns if st is not None else None,
            realpath=str(target),
        )

    def _require_observed(
        self,
        path: Path,
        action: str,
        *,
        allow_binary: bool = True,
    ) -> tuple[bytes, WorkspaceObservation]:
        canonical = path.resolve()
        observation = self._observation_store.get(canonical)
        if observation is None:
            raise PermissionError(
                f"workspace.{action} requires prior workspace.read/stat (read-before-write)"
            )
        raw = canonical.read_bytes()
        if _bytes_version(raw) != observation.version:
            raise ValueError(f"workspace.{action} file changed since last read (stale version)")
        if not allow_binary:
            try:
                raw.decode("utf-8")
            except UnicodeDecodeError as error:
                raise ValueError(
                    f"workspace.{action} cannot update binary file (requires UTF-8 text)"
                ) from error
        return raw, observation

    @staticmethod
    def _assert_symlink_stable(
        logical: Path,
        expected: Path,
        action: str,
        stage: str,
    ) -> None:
        try:
            actual = logical.resolve()
        except OSError:
            actual = logical
        if actual != expected:
            raise PermissionError(
                f"workspace.{action} symlink target changed ({stage}): "
                f"expected {expected}, got {actual}"
            )

    def _symlink_guard(
        self,
        logical: Path | None,
        expected: Path,
        action: str,
        stage: str,
    ) -> Callable[[], None] | None:
        if logical is None:
            return None
        return lambda: self._assert_symlink_stable(
            logical,
            expected,
            action,
            stage,
        )

    def _atomic_write_guarded(
        self,
        path: Path,
        data: bytes,
        *,
        logical: Path | None,
        expected: Path,
        action: str,
    ) -> None:
        guard = self._symlink_guard(
            logical,
            expected,
            action,
            "before replace",
        )
        accepts_guard = False
        if guard is not None:
            try:
                params = inspect.signature(_atomic_write).parameters.values()
                accepts_guard = any(
                    item.name == "pre_replace" or item.kind is item.VAR_KEYWORD for item in params
                )
            except (TypeError, ValueError):
                accepts_guard = False
        if accepts_guard and guard is not None:
            _atomic_write(path, data, pre_replace=guard)
        else:
            _atomic_write(path, data)

    def _write(self, arguments: Mapping[str, Any], context: ToolContext) -> ToolResult:
        _, path, logical = self._resolve_details(arguments, context)
        content = arguments.get("content")
        if not isinstance(content, str):
            raise ValueError("workspace.write requires string content")
        data = content.encode("utf-8")
        self._assert_symlink_stable(logical, path, "write", "before")
        exists = path.exists()
        if not exists and logical.is_symlink():
            raise ValueError("workspace.write refuses broken symlink target")
        if exists and not path.is_file():
            raise ValueError(f"workspace.write path {str(path)!r} is not a file")
        if exists:
            current_raw = path.read_bytes()
            try:
                current_raw.decode("utf-8")
            except UnicodeDecodeError as error:
                raise ValueError(
                    "workspace.write cannot overwrite binary file (requires UTF-8 text)"
                ) from error
            raw_before, _ = self._require_observed(path, "write", allow_binary=False)
            version_before = _bytes_version(raw_before)
            path.parent.mkdir(parents=True, exist_ok=True)
            self._atomic_write_guarded(
                path,
                data,
                logical=logical,
                expected=path,
                action="write",
            )
            self._assert_symlink_stable(logical, path, "write", "after")
            version_after = _bytes_version(data)
            observation = self._observe_bytes(path, data)
            return ToolResult(
                ok=True,
                output={
                    "path": str(path),
                    "bytes": len(data),
                    "created": False,
                    "version_before": version_before,
                    "version_after": version_after,
                    "mode": observation.mode,
                },
            )
        path.parent.mkdir(parents=True, exist_ok=True)
        self._atomic_write_guarded(
            path,
            data,
            logical=logical,
            expected=path,
            action="write",
        )
        self._assert_symlink_stable(logical, path, "write", "after")
        observation = self._observe_bytes(path, data)
        return ToolResult(
            ok=True,
            output={
                "path": str(path),
                "bytes": len(data),
                "created": True,
                "version_after": _bytes_version(data),
                "mode": observation.mode,
            },
        )

    def _stat(self, arguments: Mapping[str, Any], context: ToolContext) -> ToolResult:
        root, path, _logical = self._resolve_details(arguments, context)
        if not path.exists():
            raise ValueError(f"workspace.stat path {str(path)!r} not found")
        st = path.stat()
        kind = "symlink" if path.is_symlink() else "dir" if path.is_dir() else "file"
        if path.is_file():
            data = path.read_bytes()
            observation = self._observe_bytes(path, data)
            return ToolResult(
                ok=True,
                output={
                    "path": _relative_posix(root, path),
                    "canonical_path": str(path),
                    "kind": "file",
                    "size": st.st_size,
                    "mode": stat.S_IMODE(st.st_mode),
                    "mtime_ns": st.st_mtime_ns,
                    "version": observation.version,
                },
            )
        return ToolResult(
            ok=True,
            output={
                "path": _relative_posix(root, path),
                "canonical_path": str(path),
                "kind": kind,
                "size": st.st_size,
                "mode": stat.S_IMODE(st.st_mode),
                "mtime_ns": st.st_mtime_ns,
                "version": None,
            },
        )

    def _delete(self, arguments: Mapping[str, Any], context: ToolContext) -> ToolResult:
        _, path, logical = self._resolve_details(arguments, context)
        if not path.exists() or not path.is_file():
            raise ValueError(f"workspace.delete path {str(path)!r} not found")
        self._assert_symlink_stable(logical, path, "delete", "before")
        raw, observation = self._require_observed(path, "delete")
        _ = raw
        self._assert_symlink_stable(logical, path, "delete", "before unlink")
        path.unlink()
        self._assert_symlink_stable(logical, path, "delete", "after")
        self._observation_store.remove(path)
        return ToolResult(
            ok=True,
            output={
                "path": str(path),
                "deleted": True,
                "version_before": observation.version,
            },
        )

    def _move(self, arguments: Mapping[str, Any], context: ToolContext) -> ToolResult:
        source_arg = arguments.get("path", arguments.get("source", arguments.get("from")))
        target_arg = arguments.get(
            "destination",
            arguments.get("dest", arguments.get("to", arguments.get("target"))),
        )
        if not isinstance(source_arg, str) or not source_arg.strip():
            raise ValueError("workspace.move requires non-empty source path")
        if not isinstance(target_arg, str) or not target_arg.strip():
            raise ValueError("workspace.move requires non-empty destination path")
        _, source, source_logical = self._resolve_details(
            {"path": source_arg},
            context,
        )
        _, target, target_logical = self._resolve_details(
            {"path": target_arg},
            context,
        )
        if not source.exists() or not source.is_file():
            raise ValueError(f"workspace.move source {str(source)!r} not found")
        if source == target:
            raise ValueError("workspace.move source and destination are equal")
        if target.exists() or target_logical.is_symlink():
            raise ValueError(f"workspace.move destination exists: {str(target)!r}")
        self._assert_symlink_stable(source_logical, source, "move", "before")
        self._assert_symlink_stable(target_logical, target, "move", "before")
        raw, observation = self._require_observed(source, "move")
        target.parent.mkdir(parents=True, exist_ok=True)
        self._assert_symlink_stable(source_logical, source, "move", "before rename")
        self._assert_symlink_stable(target_logical, target, "move", "before rename")
        os.replace(source, target)
        self._assert_symlink_stable(source_logical, source, "move", "after")
        self._assert_symlink_stable(target_logical, target, "move", "after")
        self._observation_store.remove(source)
        new_observation = self._observe_bytes(target, raw)
        return ToolResult(
            ok=True,
            output={
                "path": str(source),
                "destination": str(target),
                "moved": True,
                "bytes": len(raw),
                "version": new_observation.version,
                "version_before": observation.version,
            },
        )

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
        _, path, logical = self._resolve_details(arguments, context)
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
        self._assert_symlink_stable(logical, path, "edit", "before")
        current_raw = path.read_bytes()
        try:
            current_raw.decode("utf-8")
        except UnicodeDecodeError as error:
            raise ValueError(
                "workspace.edit cannot update binary file (requires UTF-8 text)"
            ) from error
        raw_before, observation = self._require_observed(
            path,
            "edit",
            allow_binary=False,
        )
        version_before = _bytes_version(raw_before)
        try:
            text = raw_before.decode("utf-8")
        except UnicodeDecodeError as error:
            raise ValueError(
                "workspace.edit cannot update binary file (requires UTF-8 text)"
            ) from error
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
        self._atomic_write_guarded(
            path,
            new_raw,
            logical=logical,
            expected=path,
            action="edit",
        )
        self._assert_symlink_stable(logical, path, "edit", "after")
        version_after = _bytes_version(new_raw)
        self._observation_store.observe_bytes(
            path,
            new_raw,
            mode=stat.S_IMODE(path.stat().st_mode) if path.exists() else observation.mode,
            mtime_ns=path.stat().st_mtime_ns if path.exists() else None,
            realpath=str(path),
        )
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

    def _apply_patch(
        self,
        arguments: Mapping[str, Any],
        context: ToolContext,
    ) -> ToolResult:
        patch_input = arguments.get("input")
        if patch_input is None:
            patch_input = arguments.get("patch")
        if not isinstance(patch_input, str) or not patch_input.strip():
            raise ValueError("workspace.apply_patch requires non-empty string input")
        operations = _parse_apply_patch(patch_input)
        if not operations:
            raise ValueError("workspace.apply_patch contains no operations")
        plans: list[_ApplyPlan] = []
        touched: set[Path] = set()
        root: Path | None = None
        for op in operations:
            current_root, path, logical_path = self._resolve_details(
                {"path": op.path},
                context,
            )
            if root is None:
                root = current_root
            elif current_root != root:
                raise ValueError("workspace.apply_patch root mismatch")
            if path in touched:
                raise ValueError(f"workspace.apply_patch repeats path {op.path!r}")
            touched.add(path)
            if op.kind == "add":
                if op.move_to is not None:
                    raise ValueError("workspace.apply_patch add cannot move")
                if path.exists():
                    raise ValueError(f"workspace.apply_patch add target exists: {op.path!r}")
                text = _join_added_lines(op.add_lines)
                new_bytes = text.encode("utf-8")
                rel = _relative_posix(root, path)
                plans.append(
                    _ApplyPlan(
                        kind="add",
                        path=path,
                        target=None,
                        relative_path=rel,
                        relative_target=None,
                        old_text="",
                        new_text=text,
                        new_bytes=new_bytes,
                        diff=_text_diff("", text, "/dev/null", rel),
                        logical_path=logical_path,
                    )
                )
                continue
            if op.kind == "delete":
                if op.hunks or op.move_to is not None:
                    raise ValueError("workspace.apply_patch delete has no body/move")
                if not path.exists() or not path.is_file():
                    raise ValueError(f"workspace.apply_patch delete target missing: {op.path!r}")
                raw_before = self._observed_content(path)
                old_text = _decode_for_diff(raw_before)
                rel = _relative_posix(root, path)
                plans.append(
                    _ApplyPlan(
                        kind="delete",
                        path=path,
                        target=None,
                        relative_path=rel,
                        relative_target=None,
                        old_text=old_text,
                        new_text="",
                        new_bytes=None,
                        diff=_text_diff(old_text, "", rel, "/dev/null"),
                        logical_path=logical_path,
                    )
                )
                continue
            if op.kind != "update":
                raise ValueError(f"unknown apply_patch operation {op.kind!r}")
            if not op.hunks and op.move_to is None:
                raise ValueError(f"workspace.apply_patch update has no hunks: {op.path!r}")
            if not path.exists() or not path.is_file():
                raise ValueError(f"workspace.apply_patch update target missing: {op.path!r}")
            if op.hunks:
                current_raw = path.read_bytes()
                try:
                    current_raw.decode("utf-8")
                except UnicodeDecodeError as error:
                    raise ValueError(
                        "workspace.apply_patch cannot update binary file (requires UTF-8 text)"
                    ) from error
            raw_before = self._observed_content(path)
            target_path: Path | None = None
            logical_target: Path | None = None
            rel_target: str | None = None
            if op.move_to is not None:
                _, target_path, logical_target = self._resolve_details(
                    {"path": op.move_to},
                    context,
                )
                if target_path == path:
                    raise ValueError("workspace.apply_patch move target equals source")
                if target_path in touched:
                    raise ValueError(f"workspace.apply_patch repeats path {op.move_to!r}")
                if target_path.exists():
                    raise ValueError(f"workspace.apply_patch move target exists: {op.move_to!r}")
                touched.add(target_path)
                rel_target = _relative_posix(root, target_path)
            if op.hunks:
                try:
                    old_text = raw_before.decode("utf-8")
                except UnicodeDecodeError as error:
                    raise ValueError(
                        "workspace.apply_patch cannot update binary file (requires UTF-8 text)"
                    ) from error
                new_text = _apply_update_hunks(old_text, op.hunks)
                new_bytes = new_text.encode("utf-8")
            else:
                old_text = _decode_for_diff(raw_before)
                new_text = old_text
                new_bytes = raw_before
            rel = _relative_posix(root, path)
            diff = _text_diff(
                old_text,
                new_text,
                rel,
                rel_target or rel,
            )
            if target_path is not None and not diff:
                diff = f"--- a/{rel}\n+++ b/{rel_target}\n"
            plans.append(
                _ApplyPlan(
                    kind="move" if target_path is not None else "update",
                    path=path,
                    target=target_path,
                    relative_path=rel,
                    relative_target=rel_target,
                    old_text=old_text,
                    new_text=new_text,
                    new_bytes=new_bytes,
                    diff=diff,
                    logical_path=logical_path,
                    logical_target=logical_target,
                )
            )

        assert root is not None
        changed_files: list[str] = []
        operation_data: list[dict[str, Any]] = []
        for index, plan in enumerate(plans):
            if plan.relative_path not in changed_files:
                changed_files.append(plan.relative_path)
            if plan.relative_target is not None and plan.relative_target not in changed_files:
                changed_files.append(plan.relative_target)
            operation_data.append(
                {
                    "index": index,
                    "kind": plan.kind,
                    "path": plan.relative_path,
                    "status": "completed",
                    "diff": plan.diff,
                    **(
                        {"move_to": plan.relative_target}
                        if plan.relative_target is not None
                        else {}
                    ),
                }
            )

        # Все проверки и вычисления выполнены до первой записи.
        applied = 0
        try:
            for plan in plans:
                if plan.logical_path is not None:
                    self._assert_symlink_stable(
                        plan.logical_path,
                        plan.path,
                        "apply_patch",
                        "before",
                    )
                if plan.logical_target is not None and plan.target is not None:
                    self._assert_symlink_stable(
                        plan.logical_target,
                        plan.target,
                        "apply_patch",
                        "before",
                    )
                if plan.kind == "add":
                    plan.path.parent.mkdir(parents=True, exist_ok=True)
                    self._atomic_write_guarded(
                        plan.path,
                        plan.new_bytes or b"",
                        logical=plan.logical_path,
                        expected=plan.path,
                        action="apply_patch",
                    )
                    self._observe_bytes(plan.path, plan.new_bytes or b"")
                elif plan.kind == "update":
                    self._atomic_write_guarded(
                        plan.path,
                        plan.new_bytes or b"",
                        logical=plan.logical_path,
                        expected=plan.path,
                        action="apply_patch",
                    )
                    self._observe_bytes(plan.path, plan.new_bytes or b"")
                elif plan.kind == "delete":
                    plan.path.unlink()
                    self._observation_store.remove(plan.path)
                elif plan.kind == "move":
                    assert plan.target is not None
                    plan.target.parent.mkdir(parents=True, exist_ok=True)
                    self._atomic_write_guarded(
                        plan.target,
                        plan.new_bytes or b"",
                        logical=plan.logical_target,
                        expected=plan.target,
                        action="apply_patch",
                    )
                    plan.path.unlink()
                    self._observation_store.remove(plan.path)
                    self._observe_bytes(plan.target, plan.new_bytes or b"")
                if plan.logical_path is not None:
                    self._assert_symlink_stable(
                        plan.logical_path,
                        plan.path,
                        "apply_patch",
                        "after",
                    )
                if plan.logical_target is not None and plan.target is not None:
                    self._assert_symlink_stable(
                        plan.logical_target,
                        plan.target,
                        "apply_patch",
                        "after",
                    )
                applied += 1
        except Exception as error:  # noqa: BLE001
            if applied == 0:
                raise
            applied_ops = operation_data[:applied]
            applied_paths = changed_files[:applied]
            return ToolResult(
                ok=False,
                status=ToolResultStatus.PARTIAL,
                error_code="handler_error",
                error=(
                    f"workspace.apply_patch partial failure after "
                    f"{applied}/{len(plans)} operations: {error}"
                ),
                output={
                    "phase": "partial",
                    "operations": applied_ops,
                    "affected_paths": applied_paths,
                    "changed_files": applied_paths,
                    "diff": "".join(item["diff"] for item in applied_ops),
                },
            )

        return ToolResult(
            ok=True,
            output={
                "phase": "completed",
                "operations": operation_data,
                "affected_paths": changed_files,
                "changed_files": changed_files,
                "diff": "".join(plan.diff for plan in plans),
            },
        )

    def _observed_content(self, path: Path) -> bytes:
        raw, _observation = self._require_observed(path, "apply_patch")
        return raw

    def _resolve_details(
        self,
        arguments: Mapping[str, Any],
        context: ToolContext,
        *,
        default: str | None = None,
    ) -> tuple[Path, Path, Path]:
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
        return root, resolved, candidate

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


@dataclass(slots=True)
class _ApplyHunk:
    old_lines: list[str] = field(default_factory=list)
    new_lines: list[str] = field(default_factory=list)
    anchor: str | None = None


@dataclass(slots=True)
class _ApplyOperation:
    kind: str
    path: str
    move_to: str | None = None
    add_lines: list[str] = field(default_factory=list)
    hunks: list[_ApplyHunk] = field(default_factory=list)


@dataclass(slots=True)
class _ApplyPlan:
    kind: str
    path: Path
    target: Path | None
    relative_path: str
    relative_target: str | None
    old_text: str
    new_text: str
    new_bytes: bytes | None
    diff: str
    logical_path: Path | None = None
    logical_target: Path | None = None


def _patch_header_path(line: str, prefix: str) -> str:
    value = line[len(prefix) :].strip()
    if not value:
        raise ValueError(f"apply_patch {prefix!r} requires non-empty path")
    return value


def _parse_apply_patch(text: str) -> list[_ApplyOperation]:
    lines = text.splitlines()
    index = 0
    while index < len(lines) and not lines[index].strip():
        index += 1
    if index >= len(lines) or lines[index].strip() != "*** Begin Patch":
        raise ValueError("apply_patch must start with '*** Begin Patch'")
    index += 1
    operations: list[_ApplyOperation] = []
    current: _ApplyOperation | None = None
    hunk: _ApplyHunk | None = None
    ended = False

    def finish_hunk() -> None:
        nonlocal hunk
        if hunk is None:
            return
        if not hunk.old_lines and not hunk.new_lines:
            hunk = None
            return
        if current is None or current.kind != "update":
            raise ValueError("apply_patch hunk outside update")
        current.hunks.append(hunk)
        hunk = None

    while index < len(lines):
        raw = lines[index]
        index += 1
        stripped = raw.strip()
        if stripped == "*** End Patch":
            finish_hunk()
            ended = True
            break
        if raw.startswith("*** Begin Patch"):
            raise ValueError("apply_patch nested Begin Patch")
        if raw.startswith("*** Add File:"):
            finish_hunk()
            current = _ApplyOperation(
                kind="add",
                path=_patch_header_path(raw, "*** Add File:"),
            )
            operations.append(current)
            continue
        if raw.startswith("*** Delete File:"):
            finish_hunk()
            current = _ApplyOperation(
                kind="delete",
                path=_patch_header_path(raw, "*** Delete File:"),
            )
            operations.append(current)
            continue
        if raw.startswith("*** Update File:"):
            finish_hunk()
            current = _ApplyOperation(
                kind="update",
                path=_patch_header_path(raw, "*** Update File:"),
            )
            operations.append(current)
            continue
        if raw.startswith("*** Move to:"):
            finish_hunk()
            if current is None or current.kind != "update":
                raise ValueError("apply_patch Move to requires Update File")
            if current.move_to is not None:
                raise ValueError("apply_patch duplicate Move to")
            current.move_to = _patch_header_path(raw, "*** Move to:")
            continue
        if raw.startswith("@@"):
            finish_hunk()
            if current is None or current.kind != "update":
                raise ValueError("apply_patch hunk outside Update File")
            anchor_text = raw[2:].strip()
            hunk = _ApplyHunk(anchor=anchor_text or None)
            continue
        if current is None:
            if not stripped:
                continue
            raise ValueError(f"apply_patch unexpected line: {raw!r}")
        if current.kind == "add":
            if raw.startswith("+"):
                current.add_lines.append(raw[1:])
                continue
            if not stripped:
                continue
            raise ValueError(f"apply_patch add line must start with '+': {raw!r}")
        if current.kind == "delete":
            if not stripped:
                continue
            raise ValueError(f"apply_patch delete file has body line: {raw!r}")
        if hunk is None:
            if not stripped:
                continue
            raise ValueError(f"apply_patch update line outside hunk: {raw!r}")
        if raw.startswith("\\"):
            continue
        if raw == "":
            continue
        prefix = raw[0]
        content = raw[1:]
        if prefix == " ":
            hunk.old_lines.append(content)
            hunk.new_lines.append(content)
        elif prefix == "-":
            hunk.old_lines.append(content)
        elif prefix == "+":
            hunk.new_lines.append(content)
        else:
            raise ValueError(f"apply_patch bad hunk line: {raw!r}")

    if not ended:
        raise ValueError("apply_patch missing '*** End Patch'")
    if hunk is not None:
        finish_hunk()
    if current is None:
        raise ValueError("apply_patch contains no operations")
    for op in operations:
        if op.kind == "update" and not op.hunks and op.move_to is None:
            raise ValueError(f"apply_patch Update File has no hunks: {op.path!r}")
    return operations


def _join_added_lines(lines: list[str]) -> str:
    if not lines:
        return ""
    return "\n".join(lines) + "\n"


def _apply_update_hunks(text: str, hunks: list[_ApplyHunk]) -> str:
    newline = "\r\n" if "\r\n" in text else "\n"
    trailing = text.endswith(("\n", "\r"))
    lines = text.splitlines()
    for hunk in hunks:
        if not hunk.old_lines:
            raise ValueError("apply_patch update hunk has no old/context lines")
        old = hunk.old_lines
        matches = [
            start
            for start in range(0, len(lines) - len(old) + 1)
            if lines[start : start + len(old)] == old
        ]
        if not matches:
            raise ValueError(f"apply_patch hunk context not found: {old[0]!r}")
        if len(matches) > 1:
            raise ValueError(f"apply_patch hunk is ambiguous ({len(matches)} matches): {old[0]!r}")
        start = matches[0]
        lines = lines[:start] + hunk.new_lines + lines[start + len(old) :]
    result = newline.join(lines)
    if trailing and lines:
        result += newline
    return result


def _decode_for_diff(raw: bytes) -> str:
    try:
        return raw.decode("utf-8")
    except UnicodeDecodeError:
        return ""


def _text_diff(old_text: str, new_text: str, fromfile: str, tofile: str) -> str:
    return "".join(
        difflib.unified_diff(
            old_text.splitlines(keepends=True),
            new_text.splitlines(keepends=True),
            fromfile=fromfile,
            tofile=tofile,
        )
    )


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


def _atomic_write(
    path: Path,
    data: bytes,
    *,
    pre_replace: Callable[[], None] | None = None,
) -> None:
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
        if pre_replace is not None:
            pre_replace()
        os.replace(temp_path, path)
        try:
            dir_fd = os.open(path.parent, os.O_RDONLY)
            try:
                os.fsync(dir_fd)
            finally:
                os.close(dir_fd)
        except OSError:
            pass
    except BaseException:
        temp_path.unlink(missing_ok=True)
        raise


__all__ = [
    "WebFetchPolicy",
    "ArchiveTool",
    "BrowserTool",
    "ImageEditTool",
    "ImageReadTool",
    "ShellExecTool",
    "WebFetchTool",
    "DEFAULT_WORKSPACE_OBSERVATION_STORE",
    "WebSearchTool",
    "WorkspaceObservation",
    "WorkspaceObservationStore",
    "WorkspaceTool",
    "default_workspace_observation_store",
]


_DEFAULT_SANDBOX = object()


class ShellExecTool:
    """shell.exec поверх fail-closed SandboxBackend.

    Без доступного sandbox handler не запускает процесс. Args: command,
    cwd/workdir (относительно session cwd/root), timeout/timeout_s,
    max_output_bytes, optional UTF-8 stdin (max 1 MiB), optional pty bool
    (util-linux script; no resize/termios). stdin is not echoed in output.
    """

    manifest = ToolManifest(
        name="shell.exec",
        description="Execute a shell command inside a fail-closed sandbox",
        input_schema={
            "type": "object",
            "properties": {
                "description": {"type": "string", "minLength": 1},
                "command": {"type": "string", "minLength": 1},
                "cwd": {"type": "string"},
                "workdir": {"type": "string"},
                "timeout": {"type": "number", "minimum": 0.01},
                "timeout_s": {"type": "number", "minimum": 0.01},
                "max_output_bytes": {"type": "integer", "minimum": 1},
                "stdin": {
                    "type": "string",
                    "maxLength": MAX_STDIN_BYTES,
                    "description": "Optional UTF-8 stdin string (max 1 MiB)",
                },
                "pty": {
                    "type": "boolean",
                    "description": (
                        "Run command with a PTY via util-linux script "
                        "(initial geometry/raw, no dynamic resize)"
                    ),
                },
                "pty_rows": {"type": "integer", "minimum": 1, "maximum": 1000},
                "pty_cols": {"type": "integer", "minimum": 1, "maximum": 1000},
                "pty_raw": {"type": "boolean"},
                "sandbox_permissions": {
                    "type": "string",
                    "enum": [
                        "read-only",
                        "workspace-write",
                        "danger-full-access",
                    ],
                },
                "sandbox_mode": {
                    "type": "string",
                    "enum": [
                        "read-only",
                        "workspace-write",
                        "danger-full-access",
                    ],
                },
                "mode": {
                    "type": "string",
                    "enum": [
                        "read-only",
                        "workspace-write",
                        "danger-full-access",
                    ],
                },
                "justification": {"type": "string", "minLength": 1},
            },
            "required": ["command"],
            "additionalProperties": False,
        },
        risk=ToolRisk.EXECUTE,
        requires_approval=True,
        scopes=("shell.exec",),
    )

    def __init__(
        self,
        root: Path | str | None = None,
        *,
        sandbox: SandboxBackend | None | object = _DEFAULT_SANDBOX,
        runner: Any | None = None,
        default_timeout_s: float = DEFAULT_SANDBOX_TIMEOUT_S,
        default_max_output_bytes: int = DEFAULT_MAX_OUTPUT_BYTES,
        mode: SandboxMode | str = SandboxMode.WORKSPACE_WRITE,
        sandbox_mode: SandboxMode | str | None = None,
        allow_danger_full_access: bool = False,
        danger_full_access: bool | None = None,
        rlimits: SandboxRlimits | Mapping[str, Any] | None = None,
        ulimits: SandboxRlimits | Mapping[str, Any] | None = None,
    ) -> None:
        if sandbox_mode is not None:
            mode = sandbox_mode
        self._mode = coerce_sandbox_mode(mode)
        if danger_full_access is not None:
            if not isinstance(danger_full_access, bool):
                raise ValueError("danger_full_access must be bool")
            allow_danger_full_access = allow_danger_full_access or danger_full_access
        if not isinstance(allow_danger_full_access, bool):
            raise ValueError("allow_danger_full_access must be bool")
        self._allow_danger_full_access = allow_danger_full_access
        if rlimits is not None and ulimits is not None:
            raise ValueError("pass rlimits or ulimits, not both")
        selected_rlimits = rlimits if rlimits is not None else ulimits
        self._rlimits = SandboxRlimits.coerce(selected_rlimits, default=DEFAULT_RLIMITS)
        self._root = Path(root) if root is not None else None
        if sandbox is _DEFAULT_SANDBOX:
            self._sandbox: SandboxBackend | None = BwrapSandbox(
                runner=runner,
                mode=self._mode,
                allow_danger_full_access=self._allow_danger_full_access,
                rlimits=self._rlimits,
            )
        else:
            if runner is not None:
                raise ValueError("pass runner only with default bwrap sandbox")
            self._sandbox = cast(SandboxBackend | None, sandbox)
        self._default_timeout_s = self._validate_timeout_value(
            default_timeout_s,
            what="default timeout",
        )
        if (
            isinstance(default_max_output_bytes, bool)
            or not isinstance(default_max_output_bytes, int)
            or default_max_output_bytes < 1
        ):
            raise ValueError("default_max_output_bytes must be a positive integer")
        self._default_max_output_bytes = default_max_output_bytes

    @property
    def sandbox(self) -> SandboxBackend | None:
        return self._sandbox

    @property
    def mode(self) -> SandboxMode:
        return self._mode

    @property
    def sandbox_mode(self) -> SandboxMode:
        return self._mode

    @property
    def allow_danger_full_access(self) -> bool:
        return self._allow_danger_full_access

    @property
    def rlimits(self) -> SandboxRlimits:
        return self._rlimits

    async def call(self, arguments: dict[str, Any], context: ToolContext) -> ToolResult:
        command = arguments.get("command")
        if not isinstance(command, str) or not command.strip():
            raise ValueError("shell.exec requires non-empty command")
        root, cwd = self._resolve_cwd(arguments, context)
        timeout_s = self._parse_timeout(arguments)
        max_output_bytes = self._parse_max_bytes(arguments)
        stdin = self._parse_stdin(arguments)
        pty = self._parse_pty(arguments)
        pty_rows = self._parse_pty_dimension(arguments, "pty_rows")
        pty_cols = self._parse_pty_dimension(arguments, "pty_cols")
        pty_raw = self._parse_pty_raw(arguments)
        if not pty and (pty_rows is not None or pty_cols is not None or pty_raw):
            raise ValueError("shell.exec pty_rows/pty_cols/pty_raw require pty=True")
        mode = resolve_sandbox_mode(
            default=self._mode,
            arguments=arguments,
            context=context,
        )
        if mode is SandboxMode.DANGER_FULL_ACCESS and not (
            self._allow_danger_full_access or context_allows_danger_full_access(context)
        ):
            return self._danger_denied()
        sandbox = self._sandbox
        if sandbox is None:
            return self._unavailable("sandbox backend is not configured")
        try:
            available = await self._sandbox_available(sandbox)
        except Exception as error:  # noqa: BLE001 - probe must fail closed
            return self._unavailable(f"sandbox probe failed: {error}")
        if not available:
            detail = getattr(sandbox, "last_probe_error", None)
            if detail:
                return self._unavailable(f"sandbox readiness probe failed: {detail}")
            return self._unavailable("sandbox backend is unavailable")
        request = SandboxCommand(
            command=command,
            cwd=cwd,
            root=root,
            env=minimal_sandbox_env(),
            timeout_s=timeout_s,
            max_output_bytes=max_output_bytes,
            mode=mode,
            rlimits=self._rlimits,
            stdin=stdin,
            pty=pty,
            pty_rows=pty_rows,
            pty_cols=pty_cols,
            pty_raw=pty_raw,
        )
        method = getattr(sandbox, "run", None)
        if not callable(method):
            method = getattr(sandbox, "execute", None)
        if not callable(method):
            return self._unavailable("sandbox backend has no run method")
        try:
            raw = method(request)
            if inspect.isawaitable(raw):
                raw = await raw
        except SandboxDangerFullAccessError:
            return self._danger_denied()
        except SandboxUnavailableError as error:
            return self._unavailable(str(error))
        except TimeoutError:
            return self._timeout_result(
                timeout_s,
                max_output_bytes,
                mode=mode,
                extra_output=self._pty_output_metadata(
                    sandbox,
                    pty,
                    pty_rows=pty_rows,
                    pty_cols=pty_cols,
                    pty_raw=pty_raw,
                ),
            )
        result = self._normalize_result(raw)
        stdout, stderr, truncated = self._bound_output(
            result.stdout,
            result.stderr,
            max_output_bytes,
            result.truncated,
        )
        output = {
            "exit_code": result.exit_code,
            "stdout": stdout,
            "stderr": stderr,
            "truncated": truncated,
            "sandbox_mode": mode.value,
        }
        output.update(
            self._pty_output_metadata(
                sandbox,
                pty,
                pty_rows=pty_rows,
                pty_cols=pty_cols,
                pty_raw=pty_raw,
            )
        )
        if result.timed_out:
            return ToolResult(
                ok=False,
                error=f"shell.exec timeout after {timeout_s:g}s",
                status=ToolResultStatus.UNKNOWN,
                error_code="timeout",
                output=output,
            )
        return ToolResult(ok=True, status=ToolResultStatus.OK, output=output)

    def _unavailable(self, detail: str) -> ToolResult:
        return ToolResult(
            ok=False,
            error=f"shell.exec sandbox unavailable: {detail}",
            status=ToolResultStatus.OK,
            error_code="sandbox_unavailable",
        )

    @staticmethod
    def _danger_denied() -> ToolResult:
        return ToolResult(
            ok=False,
            error=(
                "shell.exec danger-full-access requires explicit opt-in "
                "(allow_danger_full_access=True); fail-closed"
            ),
            status=ToolResultStatus.OK,
            error_code="danger_full_access_denied",
        )

    def _timeout_result(
        self,
        timeout_s: float,
        max_output_bytes: int,
        *,
        mode: SandboxMode | None = None,
        extra_output: Mapping[str, Any] | None = None,
    ) -> ToolResult:
        del max_output_bytes
        output: dict[str, Any] = {
            "exit_code": None,
            "stdout": "",
            "stderr": "",
            "truncated": False,
        }
        if mode is not None:
            output["sandbox_mode"] = mode.value
        if extra_output:
            output.update(extra_output)
        return ToolResult(
            ok=False,
            error=f"shell.exec timeout after {timeout_s:g}s",
            status=ToolResultStatus.UNKNOWN,
            error_code="timeout",
            output=output,
        )

    async def _sandbox_available(self, sandbox: SandboxBackend) -> bool:
        for attr in ("probe", "is_ready", "ready", "available", "is_available"):
            value = getattr(sandbox, attr, None)
            if value is None:
                continue
            raw = value() if callable(value) else value
            if inspect.isawaitable(raw):
                raw = await raw
            return bool(raw)
        return callable(getattr(sandbox, "run", None)) or callable(
            getattr(sandbox, "execute", None)
        )

    def _normalize_result(self, raw: Any) -> SandboxResult:
        if isinstance(raw, SandboxResult):
            return raw
        if isinstance(raw, Mapping):
            stdout = raw.get("stdout", "")
            stderr = raw.get("stderr", "")
            exit_code = raw.get("exit_code", raw.get("returncode"))
            return SandboxResult(
                exit_code=exit_code,
                stdout=self._as_text(stdout),
                stderr=self._as_text(stderr),
                truncated=bool(raw.get("truncated", False)),
                timed_out=bool(raw.get("timed_out", False)),
            )
        exit_code = getattr(raw, "exit_code", getattr(raw, "returncode", None))
        stdout = getattr(raw, "stdout", "")
        stderr = getattr(raw, "stderr", "")
        return SandboxResult(
            exit_code=exit_code,
            stdout=self._as_text(stdout),
            stderr=self._as_text(stderr),
            truncated=bool(getattr(raw, "truncated", False)),
            timed_out=bool(getattr(raw, "timed_out", False)),
        )

    @staticmethod
    def _as_text(value: Any) -> str:
        if isinstance(value, bytes):
            return value.decode("utf-8", "replace")
        return str(value)

    def _resolve_cwd(
        self,
        arguments: Mapping[str, Any],
        context: ToolContext,
    ) -> tuple[Path, Path]:
        root_raw: Path | str | None = self._root
        if root_raw is None:
            root_raw = context.metadata.get("workspace_root") or context.cwd
        if root_raw is None or not str(root_raw).strip():
            raise ValueError("shell.exec requires root constructor or ToolContext cwd")
        root = Path(root_raw).expanduser().resolve()
        if not root.exists() or not root.is_dir():
            raise ValueError(f"shell.exec workspace root {str(root)!r} is not a directory")
        base = root
        context_cwd = getattr(context, "cwd", None)
        if context_cwd is not None:
            resolved_context = Path(context_cwd).expanduser().resolve()
            if resolved_context == root or root in resolved_context.parents:
                base = resolved_context
        raw_cwd = arguments.get("cwd")
        raw_workdir = arguments.get("workdir")
        if raw_cwd is not None and raw_workdir is not None and raw_cwd != raw_workdir:
            raise ValueError("shell.exec cwd and workdir conflict")
        if raw_cwd is None:
            raw_cwd = raw_workdir
        if raw_cwd is None:
            raw_cwd = "."
        if not isinstance(raw_cwd, str) or not raw_cwd.strip():
            raise ValueError("shell.exec cwd must be a non-empty string")
        candidate = Path(raw_cwd).expanduser()
        if not candidate.is_absolute():
            candidate = base / candidate
        cwd = candidate.resolve()
        if cwd != root and root not in cwd.parents:
            raise PermissionError(f"shell.exec cwd {raw_cwd!r} escapes workspace root {root}")
        if not cwd.exists():
            raise ValueError(f"shell.exec cwd {raw_cwd!r} not found")
        if not cwd.is_dir():
            raise ValueError(f"shell.exec cwd {raw_cwd!r} is not a directory")
        return root, cwd

    def _parse_timeout(self, arguments: Mapping[str, Any]) -> float:
        values: list[float] = []
        for key in ("timeout", "timeout_s"):
            if key in arguments and arguments[key] is not None:
                values.append(
                    self._validate_timeout_value(arguments[key], what=f"shell.exec {key}")
                )
        if len(values) == 2 and values[0] != values[1]:
            raise ValueError("shell.exec timeout and timeout_s conflict")
        return values[0] if values else self._default_timeout_s

    @staticmethod
    def _validate_timeout_value(raw: Any, *, what: str) -> float:
        if isinstance(raw, bool) or not isinstance(raw, (int, float)):
            raise ValueError(f"{what} must be a positive number")
        value = float(raw)
        if not math.isfinite(value) or value <= 0:
            raise ValueError(f"{what} must be a positive finite number")
        return value

    @staticmethod
    def _parse_stdin(arguments: Mapping[str, Any]) -> str | None:
        raw = arguments.get("stdin")
        if raw is None:
            return None
        try:
            return validate_sandbox_stdin(raw)
        except ValueError as error:
            raise ValueError(f"shell.exec {error}") from error

    @staticmethod
    def _parse_pty(arguments: Mapping[str, Any]) -> bool:
        raw = arguments.get("pty", False)
        if raw is None:
            return False
        if not isinstance(raw, bool):
            raise ValueError("shell.exec pty must be a boolean")
        return raw

    @staticmethod
    def _parse_pty_dimension(arguments: Mapping[str, Any], key: str) -> int | None:
        raw = arguments.get(key)
        if raw is None:
            return None
        if isinstance(raw, bool) or not isinstance(raw, int) or raw < 1 or raw > 1000:
            raise ValueError(f"shell.exec {key} must be an integer between 1 and 1000")
        return raw

    @staticmethod
    def _parse_pty_raw(arguments: Mapping[str, Any]) -> bool:
        raw = arguments.get("pty_raw", False)
        if raw is None:
            return False
        if not isinstance(raw, bool):
            raise ValueError("shell.exec pty_raw must be a boolean")
        return raw

    @staticmethod
    def _pty_output_metadata(
        sandbox: Any,
        pty_requested: bool,
        *,
        pty_rows: int | None = None,
        pty_cols: int | None = None,
        pty_raw: bool = False,
    ) -> dict[str, Any]:
        if not pty_requested:
            return {}
        effective = True
        degraded = False
        warnings: list[str] = []
        raw_meta = getattr(sandbox, "pty_metadata", None)
        if callable(raw_meta):
            try:
                raw_meta = raw_meta()
            except Exception:  # noqa: BLE001
                raw_meta = None
        if isinstance(raw_meta, Mapping):
            raw_warnings = raw_meta.get("warnings", ()) or ()
            warnings = [str(item) for item in raw_warnings]
            degraded = bool(raw_meta.get("degraded", False))
            if "available" in raw_meta:
                effective = bool(raw_meta.get("available")) and not degraded
            elif "enabled" in raw_meta:
                effective = bool(raw_meta.get("enabled")) and not degraded
            else:
                effective = not degraded
        else:
            raw_degraded = getattr(sandbox, "pty_degraded", None)
            if raw_degraded is not None:
                degraded = bool(raw_degraded)
            raw_available = getattr(sandbox, "pty_available", None)
            if raw_available is not None:
                effective = bool(raw_available) and not degraded
            else:
                effective = not degraded
            raw_warnings = getattr(sandbox, "pty_warnings", ()) or ()
            try:
                warnings = [str(item) for item in raw_warnings]
            except TypeError:
                warnings = []
        return {
            "pty_requested": True,
            "pty_effective": effective,
            "pty_degraded": degraded,
            "pty_warnings": warnings,
            "warnings": list(warnings),
            "pty_rows": pty_rows,
            "pty_cols": pty_cols,
            "pty_raw": pty_raw,
        }

    def _parse_max_bytes(self, arguments: Mapping[str, Any]) -> int:
        raw = arguments.get("max_output_bytes")
        if raw is None:
            return self._default_max_output_bytes
        if isinstance(raw, bool) or not isinstance(raw, int) or raw < 1:
            raise ValueError("shell.exec max_output_bytes must be a positive integer")
        return raw

    @staticmethod
    def _bound_output(
        stdout: str,
        stderr: str,
        max_bytes: int,
        truncated: bool,
    ) -> tuple[str, str, bool]:
        out_bytes = stdout.encode("utf-8", "replace")
        err_bytes = stderr.encode("utf-8", "replace")
        if len(out_bytes) + len(err_bytes) <= max_bytes:
            return stdout, stderr, truncated
        remaining = max_bytes
        if len(out_bytes) > remaining:
            out_bytes = out_bytes[:remaining]
            remaining = 0
        else:
            remaining -= len(out_bytes)
        err_bytes = err_bytes[:remaining]
        return (
            out_bytes.decode("utf-8", "replace"),
            err_bytes.decode("utf-8", "replace"),
            True,
        )


class ImageReadTool:
    """Read image metadata от IBlobStore без base64/bytes в output."""

    manifest = ToolManifest(
        name="image.read",
        description="Read image blob metadata and dimensions",
        input_schema={
            "type": "object",
            "properties": {
                "blob": {
                    "description": "blob://sha256, sha256 or BlobRef object",
                    "anyOf": [{"type": "string"}, {"type": "object"}],
                },
                "sha256": {"type": "string", "description": "blob sha256 hex digest"},
                "uri": {"type": "string", "description": "blob://sha256 URI"},
                "blob_ref": {
                    "description": "BlobRef object or blob://sha256",
                    "anyOf": [{"type": "string"}, {"type": "object"}],
                },
                "max_bytes": {"type": "integer", "minimum": 1},
            },
            "anyOf": [
                {"required": ["blob"]},
                {"required": ["sha256"]},
                {"required": ["uri"]},
                {"required": ["blob_ref"]},
            ],
        },
        risk=ToolRisk.READ,
        requires_approval=False,
        scopes=("image.read",),
    )

    def __init__(self, blob_store: IBlobStore) -> None:
        if not all(callable(getattr(blob_store, method, None)) for method in ("stat", "get")):
            raise ValueError("ImageReadTool requires IBlobStore-compatible store")
        self._blob_store = blob_store

    async def call(self, arguments: dict[str, Any], context: ToolContext) -> ToolResult:
        del context
        sha256, supplied_ref = self._parse_reference(arguments)
        max_bytes = self._parse_max_bytes(arguments)
        stat_ref = await self._blob_store.stat(sha256)
        if stat_ref is None:
            raise ValueError(f"image.read blob {sha256!r} not found")
        if not stat_ref.media_type.lower().startswith("image/"):
            raise ValueError(
                f"image.read blob media_type must be image/*, got {stat_ref.media_type!r}"
            )
        if supplied_ref is not None and (
            supplied_ref.sha256 != stat_ref.sha256
            or supplied_ref.media_type != stat_ref.media_type
            or supplied_ref.size != stat_ref.size
        ):
            raise ValueError("image.read BlobRef does not match stored blob metadata")
        if max_bytes is not None and stat_ref.size > max_bytes:
            raise ValueError(f"image.read blob size {stat_ref.size} exceeds max_bytes {max_bytes}")
        data = await self._blob_store.get(sha256)
        if data is None:
            raise ValueError(f"image.read blob {sha256!r} has no bytes")
        payload = bytes(data)
        if hashlib.sha256(payload).hexdigest() != sha256:
            raise ValueError("image.read blob integrity check failed")
        if len(payload) != stat_ref.size:
            raise ValueError("image.read blob size mismatch")
        if max_bytes is not None and len(payload) > max_bytes:
            raise ValueError(f"image.read blob size {len(payload)} exceeds max_bytes {max_bytes}")
        width, height = _image_dimensions(payload)
        return ToolResult(
            ok=True,
            output={
                "blob_ref": {
                    "sha256": stat_ref.sha256,
                    "media_type": stat_ref.media_type,
                    "size": stat_ref.size,
                },
                "sha256": stat_ref.sha256,
                "media_type": stat_ref.media_type,
                "size": stat_ref.size,
                "uri": f"blob://{stat_ref.sha256}",
                "width": width,
                "height": height,
            },
        )

    def _parse_max_bytes(self, arguments: Mapping[str, Any]) -> int | None:
        raw = arguments.get("max_bytes")
        if raw is None:
            return None
        if isinstance(raw, bool) or not isinstance(raw, int) or raw < 1:
            raise ValueError("image.read max_bytes must be a positive integer")
        return raw

    def _parse_reference(self, arguments: Mapping[str, Any]) -> tuple[str, BlobRef | None]:
        found: list[tuple[str, BlobRef | None]] = []
        for key in ("blob", "sha256", "uri", "blob_ref"):
            if key not in arguments or arguments[key] is None:
                continue
            found.append(self._parse_reference_value(key, arguments[key]))
        if not found:
            raise ValueError("image.read requires one of blob/sha256/uri/blob_ref")
        first_sha, first_ref = found[0]
        for sha, supplied in found[1:]:
            if sha != first_sha:
                raise ValueError("image.read conflicting blob references")
            if supplied is not None:
                if first_ref is None:
                    first_ref = supplied
                elif first_ref.media_type != supplied.media_type or first_ref.size != supplied.size:
                    raise ValueError("image.read conflicting blob metadata")
        return first_sha, first_ref

    def _parse_reference_value(self, key: str, raw: Any) -> tuple[str, BlobRef | None]:
        if key == "sha256":
            if not isinstance(raw, str):
                raise ValueError("image.read sha256 must be a string")
            validate_sha256(raw)
            return raw, None
        if key == "uri":
            if not isinstance(raw, str) or not raw.startswith("blob://"):
                raise ValueError("image.read uri must be blob://sha256")
            sha = raw[len("blob://") :].strip("/")
            validate_sha256(sha)
            return sha, None
        if isinstance(raw, str):
            value = raw[len("blob://") :].strip("/") if raw.startswith("blob://") else raw
            validate_sha256(value)
            return value, None
        if isinstance(raw, BlobRef):
            return raw.sha256, raw
        if isinstance(raw, Mapping):
            nested = raw.get("blob_ref")
            if isinstance(nested, Mapping):
                raw = nested
            if not isinstance(raw, Mapping):
                raise ValueError(f"image.read {key} must be blob://sha256 or BlobRef")
            raw_sha = raw.get("sha256")
            if not isinstance(raw_sha, str):
                raise ValueError(f"image.read {key} object requires sha256")
            validate_sha256(raw_sha)
            supplied: BlobRef | None = None
            if raw.get("media_type") is not None and raw.get("size") is not None:
                raw_media_type = raw.get("media_type")
                raw_size = raw.get("size")
                if not isinstance(raw_media_type, str) or not raw_media_type.strip():
                    raise ValueError("image.read BlobRef media_type must be a string")
                if isinstance(raw_size, bool) or not isinstance(raw_size, int) or raw_size < 0:
                    raise ValueError("image.read BlobRef size must be a non-negative integer")
                supplied = BlobRef(
                    sha256=raw_sha,
                    media_type=raw_media_type,
                    size=raw_size,
                )
            return raw_sha, supplied
        raise ValueError(f"image.read {key} must be blob://sha256 or BlobRef")


def _image_dimensions(data: bytes) -> tuple[int | None, int | None]:
    if data.startswith(b"\x89PNG\r\n\x1a\n"):
        return _png_dimensions(data)
    if data.startswith(b"\xff\xd8"):
        return _jpeg_dimensions(data)
    if data.startswith(b"RIFF") and data[8:12] == b"WEBP":
        return _webp_dimensions(data)
    return None, None


def _png_dimensions(data: bytes) -> tuple[int | None, int | None]:
    if len(data) < 24 or data[12:16] != b"IHDR":
        return None, None
    width = int.from_bytes(data[16:20], "big")
    height = int.from_bytes(data[20:24], "big")
    if width < 1 or height < 1:
        return None, None
    return width, height


def _jpeg_dimensions(data: bytes) -> tuple[int | None, int | None]:
    sof_markers = {
        0xC0,
        0xC1,
        0xC2,
        0xC3,
        0xC5,
        0xC6,
        0xC7,
        0xC9,
        0xCA,
        0xCB,
        0xCD,
        0xCE,
        0xCF,
    }
    if len(data) < 4 or data[:2] != b"\xff\xd8":
        return None, None
    index = 2
    while index + 1 < len(data):
        if data[index] != 0xFF:
            index += 1
            continue
        while index < len(data) and data[index] == 0xFF:
            index += 1
        if index >= len(data):
            return None, None
        marker = data[index]
        index += 1
        if marker in (0x01, 0xD8, 0xD9) or 0xD0 <= marker <= 0xD7:
            continue
        if index + 2 > len(data):
            return None, None
        segment_length = int.from_bytes(data[index : index + 2], "big")
        if segment_length < 2 or index + segment_length > len(data):
            return None, None
        if marker in sof_markers:
            if segment_length < 7:
                return None, None
            payload = index + 2
            height = int.from_bytes(data[payload + 1 : payload + 3], "big")
            width = int.from_bytes(data[payload + 3 : payload + 5], "big")
            if width < 1 or height < 1:
                return None, None
            return width, height
        if marker == 0xDA:
            return None, None
        index += segment_length
    return None, None


def _webp_dimensions(data: bytes) -> tuple[int | None, int | None]:
    if len(data) < 16:
        return None, None
    chunk = data[12:16]
    if chunk == b"VP8X" and len(data) >= 30:
        width = int.from_bytes(data[24:27], "little") + 1
        height = int.from_bytes(data[27:30], "little") + 1
        return width, height
    if chunk == b"VP8L" and len(data) >= 25 and data[20] == 0x2F:
        bits = int.from_bytes(data[21:25], "little")
        width = (bits & 0x3FFF) + 1
        height = ((bits >> 14) & 0x3FFF) + 1
        return width, height
    if chunk == b"VP8 " and len(data) >= 30 and data[23:26] == b"\x9d\x01\x2a":
        width = int.from_bytes(data[26:28], "little") & 0x3FFF
        height = int.from_bytes(data[28:30], "little") & 0x3FFF
        if width > 0 and height > 0:
            return width, height
    return None, None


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
