"""Production builtin tools: archive (read-only) и workspace (files)."""

from __future__ import annotations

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
from hellen_storage.psi.contracts.iota import entity_to_data

from hellen_harness.psi.contracts.alpha import (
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
    """File tool внутри разрешённого root/cwd.

    Регистрирует два инструмента:
    - `workspace.read` (scope workspace.read);
    - `workspace.write` (scope workspace.write, risk write, approval required).
    """

    manifest = ToolManifest(
        name="workspace",
        description="Read/write files within the allowed workspace root/cwd",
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
        ),
    )

    def __init__(self, root: Path | str | None = None) -> None:
        self._root = Path(root) if root is not None else None

    async def call(self, call: ToolCall, context: ToolContext) -> ToolResult:
        if call.name == "workspace.read":
            text = self._resolve(call.arguments, context).read_text(encoding="utf-8")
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
        raise ValueError(f"unknown workspace tool {call.name!r}")

    def _resolve(self, arguments: Mapping[str, Any], context: ToolContext) -> Path:
        root_raw: Path | str | None = self._root
        if root_raw is None:
            root_raw = context.metadata.get("workspace_root") or context.cwd
        if root_raw is None or not str(root_raw).strip():
            raise ValueError("workspace tool requires root constructor or ToolContext cwd")
        root = Path(root_raw).expanduser().resolve()
        raw_path = arguments.get("path")
        if not isinstance(raw_path, str) or not raw_path.strip():
            raise ValueError("workspace operation requires non-empty path")
        candidate = Path(raw_path)
        if not candidate.is_absolute():
            candidate = root / candidate
        resolved = candidate.resolve()
        if resolved != root and root not in resolved.parents:
            raise PermissionError(f"path {raw_path!r} escapes workspace root {root}")
        return resolved


__all__ = ["ArchiveTool", "WorkspaceTool"]
