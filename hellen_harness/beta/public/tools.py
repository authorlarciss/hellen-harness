"""Tool plugin registry, discovery и dispatcher (минимальный контур)."""

from __future__ import annotations

import asyncio
import hashlib
import inspect
import json
import math
import re
import time
from collections import OrderedDict
from collections.abc import Awaitable, Callable, Iterable, Mapping
from dataclasses import dataclass, replace
from datetime import UTC, datetime
from importlib.metadata import EntryPoint, entry_points
from pathlib import Path
from typing import Any, Protocol, cast

from hellen_storage.psi.contracts.alpha import IBlobStore
from packaging.specifiers import InvalidSpecifier, SpecifierSet
from packaging.version import InvalidVersion, Version

from hellen_harness.beta.public.builtin_tools import (
    ImageEditTool,
    ImageReadTool,
    ShellExecTool,
)
from hellen_harness.beta.public.grants import (
    EscalationPolicy,
    EscalationTracker,
    ToolGrantStore,
)
from hellen_harness.beta.public.profile_tools import tool_visible_for_profile
from hellen_harness.beta.public.redaction import redact_audit_input
from hellen_harness.beta.public.sandbox import (
    DEFAULT_RLIMITS,
    SandboxBackend,
    SandboxMode,
    SandboxRlimits,
    coerce_sandbox_mode,
)
from hellen_harness.beta.public.shell_jobs import ShellJobsTool
from hellen_harness.beta.public.tool_quota import ToolQuotaDecision, ToolQuotaPolicy
from hellen_harness.beta.public.tool_schema import (
    ToolValidationError,
    validate_tool_arguments,
    validate_tool_output,
)
from hellen_harness.psi.contracts.alpha import (
    TOOL_CONTRACT,
    TOOL_ENTRY_GROUP,
    ApprovalRequiredError,
    ImageBackend,
    PolicyDeniedError,
    ToolAuditDecision,
    ToolAuditEvent,
    ToolCall,
    ToolContext,
    ToolManifest,
    ToolNotExecutableError,
    ToolNotFoundError,
    ToolPolicyDecision,
    ToolResult,
    ToolResultStatus,
    ToolRisk,
    ToolSpec,
    normalize_tool_call_description,
)

ToolHandler = Callable[[ToolCall, ToolContext], ToolResult | Any | Awaitable[ToolResult | Any]]


class EntryPointLike(Protocol):
    @property
    def name(self) -> str: ...

    @property
    def group(self) -> str: ...

    def load(self) -> Any: ...


@dataclass(frozen=True, slots=True)
class RejectedToolPlugin:
    name: str
    reason: str


@dataclass(frozen=True, slots=True)
class ToolRegistration:
    plugin_name: str
    manifest: ToolManifest
    spec: ToolSpec
    handler: ToolHandler | None = None

    @property
    def name(self) -> str:
        return self.spec.name


@dataclass(frozen=True, slots=True)
class ToolRegistryState:
    available: tuple[ToolRegistration, ...]
    rejected: tuple[RejectedToolPlugin, ...]


_ARCHIVE_TYPE_NAME_RE = re.compile(r"[a-z][a-z0-9_]*(?:\.[a-z][a-z0-9_]*)+")
_ARCHIVE_TYPE_REQUIREMENT_RE = re.compile(
    r"^(?P<name>[a-z][a-z0-9_]*(?:\.[a-z][a-z0-9_]*)+)(?P<spec>.*)$"
)
_DISABLED_ARCHIVE_VERSION_MARKERS = frozenset({"disabled", "off", "unavailable"})


@dataclass(frozen=True, slots=True)
class _ArchiveTypeAvailability:
    versions: Mapping[str, str | None]
    disabled: frozenset[str]


def _normalize_available_archive_types(
    value: Mapping[str, str] | Iterable[str] | None,
) -> tuple[_ArchiveTypeAvailability | None, str | None]:
    if value is None:
        return None, None
    try:
        versions: dict[str, str | None] = {}
        disabled: set[str] = set()
        if isinstance(value, Mapping):
            for raw_name, raw_version in value.items():
                if not isinstance(raw_name, str) or not raw_name.strip():
                    raise ValueError("archive type names must be non-empty strings")
                mapped_name = raw_name.strip()
                if _ARCHIVE_TYPE_NAME_RE.fullmatch(mapped_name) is None:
                    raise ValueError(f"invalid archive type name {raw_name!r}")
                if not isinstance(raw_version, str) or not raw_version.strip():
                    raise ValueError(
                        f"archive type {mapped_name!r} version must be a non-empty string"
                    )
                mapped_version = raw_version.strip()
                if mapped_version.lower() in _DISABLED_ARCHIVE_VERSION_MARKERS:
                    disabled.add(mapped_name)
                    versions.pop(mapped_name, None)
                    continue
                try:
                    Version(mapped_version)
                except InvalidVersion as error:
                    raise ValueError(
                        f"invalid version {raw_version!r} for archive type {mapped_name!r}"
                    ) from error
                versions[mapped_name] = mapped_version
                disabled.discard(mapped_name)
            return _ArchiveTypeAvailability(versions, frozenset(disabled)), None
        if isinstance(value, (str, bytes, bytearray)):
            raise ValueError("must be a mapping or iterable of archive type names")
        entries = list(value)
        for entry in entries:
            if not isinstance(entry, str) or not entry.strip():
                raise ValueError("available archive type entries must be non-empty strings")
            text = entry.strip()
            name: str
            version_text: str | None
            if "@" in text:
                raw_name, _sep, raw_version = text.rpartition("@")
                name = raw_name.strip()
                version_text = raw_version.strip()
                if not version_text:
                    raise ValueError(f"invalid archive type entry {entry!r}")
            else:
                match = _ARCHIVE_TYPE_REQUIREMENT_RE.fullmatch(text)
                if match is None:
                    raise ValueError(f"invalid archive type entry {entry!r}")
                name = match.group("name")
                spec_text = match.group("spec").strip()
                if not spec_text:
                    version_text = None
                else:
                    clauses_text = [part.strip() for part in spec_text.split(",")]
                    if any(not clause for clause in clauses_text):
                        raise ValueError(f"invalid archive type entry {entry!r}")
                    try:
                        specifier = SpecifierSet(spec_text)
                    except InvalidSpecifier as error:
                        raise ValueError(f"invalid archive type entry {entry!r}") from error
                    clauses = list(specifier)
                    if (
                        len(clauses) == 1
                        and clauses[0].operator in {"==", "="}
                        and not clauses[0].version.endswith(".*")
                    ):
                        version_text = clauses[0].version
                    else:
                        raise ValueError(
                            f"available archive type entry {entry!r} must be "
                            "a name or name==version"
                        )
            if _ARCHIVE_TYPE_NAME_RE.fullmatch(name) is None:
                raise ValueError(f"invalid archive type name {name!r}")
            if version_text is not None:
                if version_text.lower() in _DISABLED_ARCHIVE_VERSION_MARKERS:
                    disabled.add(name)
                    versions.pop(name, None)
                    continue
                try:
                    Version(version_text)
                except InvalidVersion as error:
                    raise ValueError(
                        f"invalid version {version_text!r} for archive type {name!r}"
                    ) from error
                versions[name] = version_text
                disabled.discard(name)
            else:
                versions[name] = None
        return _ArchiveTypeAvailability(versions, frozenset(disabled)), None
    except (TypeError, ValueError) as error:
        return None, f"available_archive_types is invalid: {error}"


def _archive_type_requirement_error(
    manifest: ToolManifest,
    availability: _ArchiveTypeAvailability | None,
    availability_error: str | None,
) -> str | None:
    requirements = manifest.requires_archive_types
    if not requirements:
        return None
    if availability_error is not None:
        return f"archive type requirements cannot be verified: {availability_error}"
    if availability is None:
        return (
            "archive type requirements cannot be verified: "
            "available_archive_types registry is unavailable "
            f"(requires {', '.join(requirements)})"
        )
    problems: list[str] = []
    for requirement in requirements:
        match = _ARCHIVE_TYPE_REQUIREMENT_RE.fullmatch(requirement)
        if match is None:
            problems.append(f"invalid archive type requirement {requirement!r}")
            continue
        name = match.group("name")
        spec_text = match.group("spec").strip()
        if name in availability.disabled:
            problems.append(f"required archive type {name} is disabled")
            continue
        if name not in availability.versions:
            problems.append(f"required archive type {name} is missing or disabled")
            continue
        if not spec_text:
            continue
        available_version = availability.versions[name]
        if available_version is None:
            problems.append(
                f"required archive type {name} version is unknown (requires {spec_text})"
            )
            continue
        try:
            version = Version(available_version)
        except InvalidVersion:
            problems.append(
                f"required archive type {name} has invalid version {available_version!r}"
            )
            continue
        try:
            specifier = SpecifierSet(spec_text)
        except InvalidSpecifier:
            problems.append(f"invalid version constraint {spec_text!r} for archive type {name}")
            continue
        if version not in specifier:
            problems.append(
                f"version mismatch: required archive type {name} has version "
                f"{available_version}, requires {spec_text}"
            )
    return "; ".join(problems) if problems else None


def _installed_points() -> list[EntryPoint]:
    return list(entry_points(group=TOOL_ENTRY_GROUP))


def _version_tuple(value: str) -> tuple[int, ...]:
    parts: list[int] = []
    for part in value.strip().lstrip("v").split("."):
        if not part.isdigit():
            return (0,)
        parts.append(int(part))
    return tuple(parts) or (0,)


def _contract_error(requires: str, core: str) -> str | None:
    requires = requires.strip()
    core_version = _version_tuple(core)
    if requires in {core, f"=={core}", f"={core}"}:
        return None
    for clause in requires.split(","):
        clause = clause.strip()
        if not clause:
            return "empty contract clause"
        for operator in (">=", "<=", "==", ">", "<", "="):
            if clause.startswith(operator):
                version = _version_tuple(clause[len(operator) :])
                ok = {
                    ">=": core_version >= version,
                    "<=": core_version <= version,
                    "==": core_version == version,
                    "=": core_version == version,
                    ">": core_version > version,
                    "<": core_version < version,
                }[operator]
                if not ok:
                    return f"requires contract {requires}, harness provides {core}"
                break
        else:
            return f"invalid contract constraint {requires!r}"
    return None


def _handler_from_plugin(plugin: Any) -> ToolHandler | None:
    method = getattr(plugin, "call", None)
    if method is None:
        method = getattr(plugin, "execute", None)
    if method is None or not callable(method):
        return None
    try:
        signature = inspect.signature(method)
    except (TypeError, ValueError):
        signature = None
    first_name = ""
    if signature is not None:
        positional = [
            parameter
            for parameter in signature.parameters.values()
            if parameter.kind in (parameter.POSITIONAL_ONLY, parameter.POSITIONAL_OR_KEYWORD)
        ]
        if positional:
            first_name = positional[0].name
    use_arguments = first_name in {"arguments", "args", "input", "inputs", "payload"}

    def handler(call: ToolCall, context: ToolContext) -> ToolResult | Any | Awaitable[Any]:
        if use_arguments:
            return method(call.arguments, context)
        return method(call, context)

    return handler


def _manifest_from_spec(spec: ToolSpec) -> ToolManifest:
    return ToolManifest(
        name=spec.name,
        description=spec.description,
        input_schema=spec.input_schema,
        risk=spec.risk,
        requires_approval=spec.requires_approval,
        scopes=spec.scopes,
        timeout_s=spec.timeout_s,
        idempotent=spec.idempotent,
        description_required=spec.description_required,
        destructive=spec.destructive,
        metadata=spec.metadata,
        output_schema=spec.output_schema,
        parallel_safe=spec.parallel_safe,
        annotations=spec.annotations,
        max_result_bytes=spec.max_result_bytes,
    )


def _manifest_from_mapping(data: Mapping[str, Any]) -> ToolManifest:
    allowed = {
        "name",
        "description",
        "input_schema",
        "risk",
        "requires_approval",
        "scopes",
        "timeout_s",
        "idempotent",
        "description_required",
        "destructive",
        "metadata",
        "output_schema",
        "parallel_safe",
        "annotations",
        "max_result_bytes",
        "requires_contract",
        "tools",
        "version",
        "requires_archive_types",
    }
    values = {key: value for key, value in data.items() if key in allowed}
    for alias in (
        "requiresArchiveTypes",
        "archive_type_requirements",
    ):
        if alias in data:
            if "requires_archive_types" in values:
                raise ValueError("pass requires_archive_types or its alias, not both")
            values["requires_archive_types"] = data[alias]
            break
    return ToolManifest(**values)


def _resolve_plugin(
    loaded: Any,
    plugin_name: str,
) -> tuple[ToolManifest, ToolHandler | None] | RejectedToolPlugin:
    if isinstance(loaded, ToolManifest):
        return loaded, None
    if isinstance(loaded, ToolSpec):
        return _manifest_from_spec(loaded), None
    if isinstance(loaded, Mapping):
        try:
            return _manifest_from_mapping(loaded), None
        except (TypeError, ValueError) as error:
            return RejectedToolPlugin(plugin_name, f"invalid manifest: {error}")
    manifest_attr = getattr(loaded, "manifest", None)
    if manifest_attr is not None:
        manifest_obj: Any = manifest_attr() if callable(manifest_attr) else manifest_attr
        if isinstance(manifest_obj, ToolSpec):
            return _manifest_from_spec(manifest_obj), _handler_from_plugin(loaded)
        if isinstance(manifest_obj, ToolManifest):
            return manifest_obj, _handler_from_plugin(loaded)
        return RejectedToolPlugin(
            plugin_name,
            "manifest property must return ToolManifest or ToolSpec",
        )
    if callable(loaded):
        try:
            produced = loaded()
        except Exception as error:  # плагин не должен ронять продукт
            return RejectedToolPlugin(plugin_name, f"factory failed: {error!r}")
        return _resolve_plugin(produced, plugin_name)
    return RejectedToolPlugin(plugin_name, "entry point must provide ToolManifest or tool plugin")


def discover_tools(
    entry_points_iter: Iterable[EntryPointLike] | None = None,
    *,
    core_contract: str = TOOL_CONTRACT,
    builtins: Iterable[Any] = (),
    available_archive_types: Mapping[str, str] | Iterable[str] | None = None,
) -> ToolRegistryState:
    """Найти tool plugins по entry group `hellen.tool` и builtin tools."""
    availability, availability_error = _normalize_available_archive_types(available_archive_types)
    points = list(entry_points_iter) if entry_points_iter is not None else _installed_points()
    registrations: list[ToolRegistration] = []
    rejected: list[RejectedToolPlugin] = []
    seen_tools: set[str] = set()
    seen_points: set[str] = set()

    def add(loaded: Any, plugin_name: str) -> None:
        resolved = _resolve_plugin(loaded, plugin_name)
        if isinstance(resolved, RejectedToolPlugin):
            rejected.append(resolved)
            return
        manifest, handler = resolved
        contract_error = _contract_error(manifest.requires_contract, core_contract)
        if contract_error is not None:
            rejected.append(RejectedToolPlugin(plugin_name, contract_error))
            return
        requirement_error = _archive_type_requirement_error(
            manifest,
            availability,
            availability_error,
        )
        if requirement_error is not None:
            rejected.append(RejectedToolPlugin(plugin_name, requirement_error))
            return
        specs = manifest.specs
        names = [spec.name for spec in specs]
        if any(name.startswith("mcp.") for name in names) and not getattr(
            loaded, "is_mcp_adapter", False
        ):
            rejected.append(
                RejectedToolPlugin(
                    plugin_name,
                    "mcp. namespace is reserved for MCPToolAdapter",
                )
            )
            return
        if any(name in seen_tools for name in names) or len(set(names)) != len(names):
            rejected.append(RejectedToolPlugin(plugin_name, "duplicate tool name"))
            return
        for spec in specs:
            seen_tools.add(spec.name)
            registrations.append(
                ToolRegistration(
                    plugin_name=plugin_name,
                    manifest=manifest,
                    spec=spec,
                    handler=handler,
                )
            )

    for builtin in builtins:
        manifest_name = getattr(builtin, "name", None)
        if isinstance(builtin, ToolManifest):
            plugin_name = builtin.name
        elif hasattr(builtin, "manifest"):
            manifest_obj = builtin.manifest
            plugin_name = (
                manifest_obj.name
                if isinstance(manifest_obj, ToolManifest)
                else str(manifest_name or "builtin")
            )
        else:
            plugin_name = str(manifest_name or "builtin")
        add(builtin, plugin_name)

    for point in points:
        if point.group != TOOL_ENTRY_GROUP:
            continue
        if point.name in seen_points:
            rejected.append(RejectedToolPlugin(point.name, "duplicate entry point"))
            continue
        seen_points.add(point.name)
        try:
            loaded = point.load()
        except Exception as error:  # pragma: no cover - плагин не должен ронять продукт
            rejected.append(RejectedToolPlugin(point.name, f"import failed: {error!r}"))
            continue
        add(loaded, point.name)

    registrations.sort(key=lambda item: item.spec.name)
    rejected.sort(key=lambda item: (item.name, item.reason))
    return ToolRegistryState(tuple(registrations), tuple(rejected))


class ToolRegistry:
    """Реестр инструментов, найденных через `hellen.tool` + builtins."""

    def __init__(
        self,
        entry_points_iter: Iterable[EntryPointLike] | None = None,
        *,
        core_contract: str = TOOL_CONTRACT,
        builtins: Iterable[Any] = (),
        available_archive_types: Mapping[str, str] | Iterable[str] | None = None,
        blob_store: IBlobStore | None = None,
        image_backend: ImageBackend | None = None,
        backend: ImageBackend | None = None,
        shell_sandbox: SandboxBackend | None = None,
        shell_root: Path | str | None = None,
        sandbox: SandboxBackend | None = None,
        mcp_adapters: Iterable[Any] = (),
        browser_tool: Any | None = None,
        job_manager: Any | None = None,
        shell_sandbox_mode: SandboxMode | str | None = None,
        sandbox_mode: SandboxMode | str | None = None,
        shell_allow_danger_full_access: bool = False,
        allow_danger_full_access: bool = False,
        shell_rlimits: SandboxRlimits | Mapping[str, Any] | None = None,
        sandbox_rlimits: SandboxRlimits | Mapping[str, Any] | None = None,
    ) -> None:
        if shell_sandbox is not None and sandbox is not None:
            raise ValueError("pass shell_sandbox or sandbox, not both")
        if (
            shell_sandbox_mode is not None
            and sandbox_mode is not None
            and coerce_sandbox_mode(shell_sandbox_mode) is not coerce_sandbox_mode(sandbox_mode)
        ):
            raise ValueError("pass shell_sandbox_mode or sandbox_mode, not both")
        resolved_mode = (
            shell_sandbox_mode
            if shell_sandbox_mode is not None
            else sandbox_mode
            if sandbox_mode is not None
            else SandboxMode.WORKSPACE_WRITE
        )
        resolved_mode_enum = coerce_sandbox_mode(resolved_mode)
        resolved_allow_danger = bool(shell_allow_danger_full_access or allow_danger_full_access)
        if shell_rlimits is not None and sandbox_rlimits is not None:
            raise ValueError("pass shell_rlimits or sandbox_rlimits, not both")
        resolved_rlimits = SandboxRlimits.coerce(
            shell_rlimits if shell_rlimits is not None else sandbox_rlimits,
            default=DEFAULT_RLIMITS,
        )
        resolved_shell_sandbox = shell_sandbox if shell_sandbox is not None else sandbox
        if image_backend is not None and backend is not None and image_backend is not backend:
            raise ValueError("pass image_backend or backend, not both")
        resolved_backend = image_backend if image_backend is not None else backend
        all_builtins = list(builtins)
        if blob_store is not None:
            all_builtins.append(ImageReadTool(blob_store))
        if blob_store is not None and resolved_backend is not None:
            all_builtins.append(ImageEditTool(blob_store, resolved_backend))
        if resolved_shell_sandbox is not None:
            all_builtins.append(
                ShellExecTool(
                    shell_root,
                    sandbox=resolved_shell_sandbox,
                    mode=resolved_mode_enum,
                    allow_danger_full_access=resolved_allow_danger,
                    rlimits=resolved_rlimits,
                )
            )
        if job_manager is not None:
            all_builtins.append(ShellJobsTool(job_manager))
        elif resolved_shell_sandbox is not None:
            all_builtins.append(
                ShellJobsTool(
                    sandbox=resolved_shell_sandbox,
                    root=shell_root,
                    mode=resolved_mode_enum,
                    allow_danger_full_access=resolved_allow_danger,
                    rlimits=resolved_rlimits,
                )
            )
        self._mcp_adapters = tuple(mcp_adapters)
        all_builtins.extend(self._mcp_adapters)
        if browser_tool is not None:
            all_builtins.append(browser_tool)
        closeables: list[Any] = []
        seen_closeable: set[int] = set()
        for item in all_builtins:
            if id(item) in seen_closeable:
                continue
            if callable(getattr(item, "aclose", None)) or callable(getattr(item, "close", None)):
                seen_closeable.add(id(item))
                closeables.append(item)
        self._closeables = tuple(closeables)
        self._closed = False
        self._state = discover_tools(
            entry_points_iter,
            core_contract=core_contract,
            builtins=all_builtins,
            available_archive_types=available_archive_types,
        )
        self._by_name = {item.spec.name: item for item in self._state.available}

    @property
    def available(self) -> tuple[ToolRegistration, ...]:
        return self._state.available

    @property
    def rejected(self) -> tuple[RejectedToolPlugin, ...]:
        return self._state.rejected

    @property
    def tools(self) -> tuple[ToolSpec, ...]:
        return tuple(item.spec for item in self._state.available)

    def list_tools(self) -> tuple[ToolSpec, ...]:
        return self.tools

    @property
    def mcp_adapters(self) -> tuple[Any, ...]:
        return self._mcp_adapters

    async def aclose(self) -> None:
        if self._closed:
            return
        self._closed = True
        seen: set[int] = set()
        for item in (*self._mcp_adapters, *self._closeables):
            if id(item) in seen:
                continue
            seen.add(id(item))
            close = getattr(item, "aclose", None)
            if not callable(close):
                close = getattr(item, "close", None)
            if callable(close):
                result = close()
                if inspect.isawaitable(result):
                    await result

    async def close(self) -> None:
        await self.aclose()

    @property
    def manifests(self) -> tuple[ToolManifest, ...]:
        seen: dict[str, ToolManifest] = {}
        for item in self._state.available:
            seen[item.manifest.name] = item.manifest
        return tuple(seen[key] for key in sorted(seen))

    def get(self, name: str) -> ToolRegistration:
        try:
            return self._by_name[name]
        except KeyError as error:
            reasons = {item.name: item.reason for item in self._state.rejected}
            if name in reasons:
                raise ToolNotFoundError(f"tool {name!r} rejected: {reasons[name]}") from error
            raise ToolNotFoundError(f"tool {name!r} not found") from error

    def get_spec(self, name: str) -> ToolSpec:
        return self.get(name).spec

    def __contains__(self, name: object) -> bool:
        return isinstance(name, str) and name in self._by_name

    def __len__(self) -> int:
        return len(self._by_name)

    @classmethod
    async def from_mcp(
        cls,
        servers: Iterable[Any],
        *,
        allowed_servers: Iterable[str] | None = None,
        timeout_s: float | None = None,
        protocol_version: str | None = None,
        client_factory: Any = None,
        entry_points_iter: Iterable[EntryPointLike] | None = None,
        core_contract: str = TOOL_CONTRACT,
        builtins: Iterable[Any] = (),
        **kwargs: Any,
    ) -> ToolRegistry:
        from hellen_harness.beta.public.mcp import McpToolAdapter

        adapter = McpToolAdapter(
            servers,
            allowed_servers=allowed_servers,
            timeout_s=timeout_s,
            protocol_version=protocol_version,
            client_factory=client_factory,
        )
        await adapter.discover()
        registry = cls(
            entry_points_iter,
            core_contract=core_contract,
            builtins=builtins,
            mcp_adapters=(adapter,),
            **kwargs,
        )
        return registry


class ToolPolicy(Protocol):
    """Минимальный policy-порт для tool dispatcher."""

    def decide(
        self,
        spec: ToolSpec,
        call: ToolCall,
        context: ToolContext,
    ) -> ToolPolicyDecision | Awaitable[ToolPolicyDecision]: ...


class ToolApprovalGate(Protocol):
    """Минимальный approval-порт для tool dispatcher."""

    def check(
        self,
        spec: ToolSpec,
        call: ToolCall,
        context: ToolContext,
    ) -> bool | Awaitable[bool]: ...


ToolAuditSink = Callable[[ToolAuditEvent], None | Awaitable[None]]
TOOL_AUDIT_UNAVAILABLE_ERROR_CODE = "audit_unavailable"
TOOL_AUDIT_UNAVAILABLE = TOOL_AUDIT_UNAVAILABLE_ERROR_CODE
AUDIT_UNAVAILABLE_ERROR_CODE = TOOL_AUDIT_UNAVAILABLE_ERROR_CODE
TOOL_AUDIT_DEGRADED_KEY = "audit_degraded"


class _AuditUnavailableError(Exception):
    """Internal signal: fail-closed audit sink rejected a dangerous action."""


TOOL_IDEMPOTENT_REPLAY_KEY = "idempotent_replay"
DEFAULT_IDEMPOTENCY_TTL_S = 300.0
DEFAULT_IDEMPOTENCY_MAX_ENTRIES = 1024


@dataclass(frozen=True, slots=True)
class ToolIdempotencyEntry:
    """Кэшированный успешный результат idempotent tool call."""

    key: str
    tool: str
    result: ToolResult
    stored_at: float
    expires_at: float | None

    def expired(self, now: float) -> bool:
        return self.expires_at is not None and now >= self.expires_at


class ToolIdempotencyCache:
    """In-memory TTL/LRU cache успешных idempotent tool results.

    Ключ формируется dispatcher как canonical JSON из tool name, canonical
    input hash, session_id, cwd, project и actor. Основное назначение — не
    выполнять handler повторно для идентичного успешного вызова.
    """

    def __init__(
        self,
        ttl_s: float | None = DEFAULT_IDEMPOTENCY_TTL_S,
        max_entries: int = DEFAULT_IDEMPOTENCY_MAX_ENTRIES,
        clock: Callable[[], Any] | None = None,
    ) -> None:
        if ttl_s is not None:
            if (
                isinstance(ttl_s, bool)
                or not isinstance(ttl_s, (int, float))
                or not math.isfinite(ttl_s)
                or ttl_s <= 0
            ):
                raise ValueError("idempotency ttl_s must be a positive finite number or None")
            ttl_s = float(ttl_s)
        if isinstance(max_entries, bool) or not isinstance(max_entries, int) or max_entries < 1:
            raise ValueError("idempotency max_entries must be a positive integer")
        self._ttl_s = ttl_s
        self._max_entries = max_entries
        self._clock: Callable[[], Any] = clock or time.monotonic
        self._entries: OrderedDict[str, ToolIdempotencyEntry] = OrderedDict()

    @property
    def ttl_s(self) -> float | None:
        return self._ttl_s

    @property
    def max_entries(self) -> int:
        return self._max_entries

    @property
    def clock(self) -> Callable[[], Any]:
        return self._clock

    def _now(self) -> float:
        raw = self._clock()
        if isinstance(raw, datetime):
            return raw.timestamp()
        if isinstance(raw, (int, float)) and not isinstance(raw, bool):
            return float(raw)
        raise TypeError("idempotency clock must return a number or datetime")

    def _purge_expired(self, now: float) -> None:
        expired = [key for key, entry in self._entries.items() if entry.expired(now)]
        for key in expired:
            self._entries.pop(key, None)

    @staticmethod
    def make_key(
        tool_name: str,
        input_hash: str,
        *,
        session_id: str | None = None,
        cwd: str | None = None,
        project: str | None = None,
        actor: str | None = None,
    ) -> str:
        payload = {
            "tool": tool_name,
            "input_hash": input_hash,
            "session_id": session_id,
            "cwd": cwd,
            "project": project,
            "actor": actor,
        }
        return json.dumps(
            payload,
            ensure_ascii=False,
            sort_keys=True,
            separators=(",", ":"),
        )

    def get(self, key: str) -> ToolResult | None:
        now = self._now()
        self._purge_expired(now)
        entry = self._entries.get(key)
        if entry is None:
            return None
        if entry.expired(now):
            self._entries.pop(key, None)
            return None
        self._entries.move_to_end(key)
        return entry.result

    def set(
        self,
        key: str,
        result: ToolResult,
        *,
        tool: str = "",
    ) -> ToolIdempotencyEntry:
        if not isinstance(result, ToolResult):
            raise TypeError("idempotency cache accepts ToolResult only")
        now = self._now()
        self._purge_expired(now)
        expires_at = now + self._ttl_s if self._ttl_s is not None else None
        entry = ToolIdempotencyEntry(
            key=key,
            tool=tool,
            result=result,
            stored_at=now,
            expires_at=expires_at,
        )
        self._entries.pop(key, None)
        self._entries[key] = entry
        while len(self._entries) > self._max_entries:
            self._entries.popitem(last=False)
        return entry

    def put(self, key: str, result: ToolResult, *, tool: str = "") -> ToolIdempotencyEntry:
        return self.set(key, result, tool=tool)

    def store(self, key: str, result: ToolResult, *, tool: str = "") -> ToolIdempotencyEntry:
        return self.set(key, result, tool=tool)

    def clear(self) -> None:
        self._entries.clear()

    def invalidate(
        self,
        key: str | None = None,
        *,
        tool: str | None = None,
    ) -> int:
        self._purge_expired(self._now())
        if key is None and tool is None:
            removed = len(self._entries)
            self._entries.clear()
            return removed
        removed = 0
        if key is not None and self._entries.pop(key, None) is not None:
            removed += 1
        if tool is not None:
            for entry_key, entry in list(self._entries.items()):
                matched = entry.tool == tool
                if not matched:
                    try:
                        decoded = json.loads(entry_key)
                    except (TypeError, ValueError):
                        decoded = None
                    matched = isinstance(decoded, dict) and decoded.get("tool") == tool
                if matched:
                    self._entries.pop(entry_key, None)
                    removed += 1
        return removed

    def keys(self) -> tuple[str, ...]:
        self._purge_expired(self._now())
        return tuple(self._entries.keys())

    def entries(self) -> tuple[ToolIdempotencyEntry, ...]:
        self._purge_expired(self._now())
        return tuple(self._entries.values())

    def __len__(self) -> int:
        self._purge_expired(self._now())
        return len(self._entries)

    def __contains__(self, key: object) -> bool:
        if not isinstance(key, str):
            return False
        return self.get(key) is not None


ToolPolicyLike = (
    ToolPolicy | Callable[..., ToolPolicyDecision | Awaitable[ToolPolicyDecision]] | None
)
ToolApprovalLike = ToolApprovalGate | Callable[..., bool | Awaitable[bool]] | None


def _clock() -> datetime:
    return datetime.now(UTC)


def _payload_hash(payload: Any) -> str:
    canonical = json.dumps(
        payload,
        ensure_ascii=False,
        sort_keys=True,
        separators=(",", ":"),
        default=str,
    )
    return "sha256:" + hashlib.sha256(canonical.encode("utf-8")).hexdigest()


def _call_flexible(
    fn: Callable[..., Any],
    spec: ToolSpec,
    call: ToolCall,
    context: ToolContext,
) -> Any:
    try:
        signature = inspect.signature(fn)
    except (TypeError, ValueError):
        return fn(spec, call, context)
    positional = [
        parameter
        for parameter in signature.parameters.values()
        if parameter.kind in (parameter.POSITIONAL_ONLY, parameter.POSITIONAL_OR_KEYWORD)
    ]
    has_varargs = any(
        parameter.kind is parameter.VAR_POSITIONAL for parameter in signature.parameters.values()
    )
    if has_varargs or len(positional) >= 3:
        return fn(spec, call, context)
    if len(positional) == 2:
        return fn(call, context)
    if len(positional) == 1:
        return fn(call)
    return fn()


async def _maybe_await(value: Any) -> Any:
    if inspect.isawaitable(value):
        return await value
    return value


class ToolDispatcher:
    """Исполняет tool call с policy, approval, scopes и audit-минимумом."""

    def __init__(
        self,
        registry: ToolRegistry,
        *,
        policy: ToolPolicyLike = None,
        approval_gate: ToolApprovalLike = None,
        audit_sink: ToolAuditSink | None = None,
        quota_policy: ToolQuotaPolicy | None = None,
        quota: ToolQuotaPolicy | None = None,
        grant_store: ToolGrantStore | None = None,
        grants: ToolGrantStore | None = None,
        escalation_policy: EscalationPolicy | None = None,
        escalation_tracker: EscalationTracker | None = None,
        max_escalations_per_call_turn: int | None = None,
        max_escalations_per_session: int | None = None,
        clock: Callable[[], datetime] = _clock,
        idempotency_cache: ToolIdempotencyCache | None = None,
        idempotency: bool | None = None,
        idempotency_enabled: bool | None = None,
        enable_idempotency: bool | None = None,
        idempotency_ttl_s: float | None = DEFAULT_IDEMPOTENCY_TTL_S,
        idempotency_max_entries: int = DEFAULT_IDEMPOTENCY_MAX_ENTRIES,
        idempotency_clock: Callable[[], Any] | None = None,
    ) -> None:
        if quota_policy is not None and quota is not None:
            raise ValueError("pass quota_policy or quota, not both")
        if grant_store is not None and grants is not None:
            raise ValueError("pass grant_store or grants, not both")
        if escalation_tracker is not None and escalation_policy is not None:
            raise ValueError("pass escalation_tracker or escalation_policy, not both")
        resolved_policy = escalation_policy or EscalationPolicy()
        if max_escalations_per_call_turn is not None or max_escalations_per_session is not None:
            resolved_policy = EscalationPolicy(
                max_per_call_turn=(
                    max_escalations_per_call_turn
                    if max_escalations_per_call_turn is not None
                    else resolved_policy.max_per_call_turn
                ),
                max_per_session=(
                    max_escalations_per_session
                    if max_escalations_per_session is not None
                    else resolved_policy.max_per_session
                ),
            )
        self._registry = registry
        self._policy = policy
        self._approval_gate = approval_gate
        self._audit_sink = audit_sink
        self._quota_policy = quota_policy if quota_policy is not None else quota
        self._grant_store = grant_store if grant_store is not None else grants
        self._escalation_tracker = escalation_tracker or EscalationTracker(resolved_policy)
        self._clock = clock
        self._audit: list[ToolAuditEvent] = []
        self._audit_degraded_count = 0
        self._last_audit_error: str | None = None
        requested_idempotency = any(
            value is True for value in (idempotency, idempotency_enabled, enable_idempotency)
        )
        if idempotency_cache is not None:
            self._idempotency_cache: ToolIdempotencyCache | None = idempotency_cache
        elif requested_idempotency:
            self._idempotency_cache = ToolIdempotencyCache(
                ttl_s=idempotency_ttl_s,
                max_entries=idempotency_max_entries,
                clock=idempotency_clock or clock,
            )
        else:
            self._idempotency_cache = None

    @property
    def registry(self) -> ToolRegistry:
        return self._registry

    @property
    def audit(self) -> tuple[ToolAuditEvent, ...]:
        return tuple(self._audit)

    @property
    def audit_events(self) -> tuple[ToolAuditEvent, ...]:
        return self.audit

    @property
    def audit_sink(self) -> ToolAuditSink | None:
        return self._audit_sink

    @property
    def idempotency_cache(self) -> ToolIdempotencyCache | None:
        return self._idempotency_cache

    @property
    def idempotency_enabled(self) -> bool:
        return self._idempotency_cache is not None

    def clear_idempotency_cache(self) -> None:
        if self._idempotency_cache is not None:
            self._idempotency_cache.clear()

    def invalidate_idempotency(
        self,
        key: str | None = None,
        *,
        tool: str | None = None,
    ) -> int:
        if self._idempotency_cache is None:
            return 0
        return self._idempotency_cache.invalidate(key, tool=tool)

    @property
    def audit_degraded(self) -> bool:
        return self._audit_degraded_count > 0 or any(event.audit_degraded for event in self._audit)

    @property
    def audit_degraded_count(self) -> int:
        return self._audit_degraded_count

    @property
    def audit_degraded_events(self) -> tuple[ToolAuditEvent, ...]:
        return tuple(event for event in self._audit if event.audit_degraded)

    @property
    def last_audit_error(self) -> str | None:
        return self._last_audit_error

    @property
    def audit_error(self) -> str | None:
        return self._last_audit_error

    @property
    def audit_metadata(self) -> dict[str, Any]:
        return {
            TOOL_AUDIT_DEGRADED_KEY: self.audit_degraded,
            "audit_degraded_count": self._audit_degraded_count,
            "last_audit_error": self._last_audit_error,
        }

    @property
    def audit_available(self) -> bool:
        return not self.audit_degraded

    @property
    def quota_policy(self) -> ToolQuotaPolicy | None:
        return self._quota_policy

    @property
    def grant_store(self) -> ToolGrantStore | None:
        return self._grant_store

    @property
    def escalation_tracker(self) -> EscalationTracker:
        return self._escalation_tracker

    @staticmethod
    def _is_escalation(call: ToolCall, context: ToolContext) -> bool:
        def truthy(value: object) -> bool:
            if isinstance(value, bool):
                return value
            if isinstance(value, str):
                return value.strip().lower() in {"1", "true", "yes", "on"}
            return False

        if context.escalation:
            return True
        context_mode = getattr(context, "sandbox_mode", None)
        if isinstance(context_mode, str) and context_mode.strip().lower() == "danger-full-access":
            return True
        meta = context.metadata or {}
        if any(
            truthy(meta.get(key))
            for key in ("escalation", "escalate", "sandbox_escalation", "request_escalation")
        ):
            return True
        for key in (
            "sandbox_permissions",
            "sandbox_permission",
            "sandbox_mode",
            "sandbox",
            "mode",
            "requested_mode",
            "requested_sandbox_mode",
        ):
            value = meta.get(key)
            if isinstance(value, str) and value.strip().lower() == "danger-full-access":
                return True
        args = call.arguments
        if any(
            truthy(args.get(key))
            for key in (
                "escalation",
                "escalate",
                "sandbox_escalation",
                "request_escalation",
                "escalation_attempt",
                "is_escalation",
                "danger_full_access",
            )
        ):
            return True
        for key in (
            "sandbox_permissions",
            "sandbox_mode",
            "mode",
            "requested_mode",
            "requested_sandbox_mode",
        ):
            raw_mode = args.get(key)
            if isinstance(raw_mode, str) and raw_mode.strip().lower() == "danger-full-access":
                return True
        return False

    def _tracker_for_gate(self, gate: ToolApprovalLike) -> EscalationTracker:
        value = getattr(gate, "escalation_tracker", None)
        if isinstance(value, EscalationTracker):
            return value
        return self._escalation_tracker

    @staticmethod
    def _visible_in_context(spec: ToolSpec, context: ToolContext) -> bool:
        if context.allowed_tools is not None:
            if not context.allowed_tools:
                return False
            if spec.name in context.allowed_tools:
                return True
            return any(scope in context.allowed_tools for scope in spec.scopes)
        if context.profile is not None:
            return tool_visible_for_profile(spec, context.profile)
        return True

    @staticmethod
    def idempotency_key(call: ToolCall, context: ToolContext) -> str:
        normalized = normalize_tool_call_description(call)
        return ToolIdempotencyCache.make_key(
            normalized.name,
            _payload_hash(normalized.arguments),
            session_id=str(context.session_id) if context.session_id is not None else None,
            cwd=context.cwd,
            project=context.project,
            actor=context.actor.value,
        )

    @staticmethod
    def _requires_fail_closed_audit(spec: ToolSpec) -> bool:
        return spec.destructive or spec.risk in {
            ToolRisk.WRITE,
            ToolRisk.EXECUTE,
            ToolRisk.NETWORK,
        }

    async def execute(
        self,
        call: ToolCall,
        context: ToolContext | None = None,
        *,
        approval_gate: ToolApprovalLike = None,
    ) -> ToolResult:
        try:
            return await self._execute(
                call,
                context,
                approval_gate=approval_gate,
            )
        except _AuditUnavailableError as error:
            return ToolResult(
                call_id=call.id,
                name=call.name,
                ok=False,
                error=f"audit sink unavailable: {error}",
                status=ToolResultStatus.OK,
                error_code=TOOL_AUDIT_UNAVAILABLE_ERROR_CODE,
            )

    async def _execute(
        self,
        call: ToolCall,
        context: ToolContext | None = None,
        *,
        approval_gate: ToolApprovalLike = None,
    ) -> ToolResult:
        ctx = context or ToolContext()
        raw_arguments = dict(call.arguments)
        call = normalize_tool_call_description(call)
        input_hash = _payload_hash(call.arguments)
        input_redacted = redact_audit_input(raw_arguments)
        try:
            registration = self._registry.get(call.name)
        except ToolNotFoundError:
            await self._emit(
                ToolAuditEvent(
                    call_id=call.id,
                    tool=call.name,
                    actor=ctx.actor,
                    decision=ToolAuditDecision.DENIED,
                    reason="unknown tool",
                    input_hash=input_hash,
                    input_redacted=input_redacted,
                    error_code="unknown_tool",
                    status=ToolResultStatus.OK,
                    at=self._clock(),
                )
            )
            raise

        spec = registration.spec
        if not self._visible_in_context(spec, ctx):
            await self._emit(
                ToolAuditEvent(
                    call_id=call.id,
                    tool=call.name,
                    actor=ctx.actor,
                    decision=ToolAuditDecision.DENIED,
                    reason="tool not visible in profile",
                    input_hash=input_hash,
                    input_redacted=input_redacted,
                    error_code="permission_denied",
                    status=ToolResultStatus.OK,
                    at=self._clock(),
                )
            )
            raise PolicyDeniedError(f"tool {call.name!r} is not visible in profile")
        try:
            validate_tool_arguments(
                spec.input_schema,
                raw_arguments,
                allow_reserved_description=True,
            )
        except ToolValidationError as error:
            message = f"invalid arguments for tool {call.name!r}: {error}"
            result = ToolResult(
                call_id=call.id,
                name=call.name,
                ok=False,
                error=message,
                status=ToolResultStatus.OK,
                error_code="invalid_arguments",
            )
            await self._emit(
                ToolAuditEvent(
                    call_id=call.id,
                    tool=call.name,
                    actor=ctx.actor,
                    decision=ToolAuditDecision.ERROR,
                    reason="invalid arguments",
                    input_hash=input_hash,
                    input_redacted=input_redacted,
                    error=message,
                    status=result.status,
                    error_code=result.error_code,
                    at=self._clock(),
                )
            )
            return result
        if spec.description_required and (call.description is None or not call.description.strip()):
            message = f"tool {call.name!r} requires description"
            result = ToolResult(
                call_id=call.id,
                name=call.name,
                ok=False,
                error=message,
                status=ToolResultStatus.OK,
                error_code="description_required",
            )
            await self._emit(
                ToolAuditEvent(
                    call_id=call.id,
                    tool=call.name,
                    actor=ctx.actor,
                    decision=ToolAuditDecision.ERROR,
                    reason="description_required",
                    input_hash=input_hash,
                    input_redacted=input_redacted,
                    error=message,
                    status=result.status,
                    error_code=result.error_code,
                    at=self._clock(),
                )
            )
            return result
        if self._requires_fail_closed_audit(spec):
            await self._emit(
                ToolAuditEvent(
                    call_id=call.id,
                    tool=call.name,
                    actor=ctx.actor,
                    decision=ToolAuditDecision.ALLOWED,
                    reason="audit preflight",
                    input_hash=input_hash,
                    input_redacted=input_redacted,
                    metadata={"phase": "preflight", "fail_closed": True},
                    at=self._clock(),
                ),
                fail_closed=True,
            )
        quota_decision = await self._acquire_quota(spec, call, ctx)
        if quota_decision is not None and not quota_decision.allowed:
            error_code = quota_decision.error_code or "rate_limited"
            reason = quota_decision.reason or error_code
            if error_code not in reason:
                reason = f"{error_code}: {reason}"
            result = ToolResult(
                call_id=call.id,
                name=call.name,
                ok=False,
                error=reason,
                status=ToolResultStatus.OK,
                error_code=error_code,
            )
            await self._emit(
                ToolAuditEvent(
                    call_id=call.id,
                    tool=call.name,
                    actor=ctx.actor,
                    decision=ToolAuditDecision.DENIED,
                    reason=reason,
                    input_hash=input_hash,
                    input_redacted=input_redacted,
                    error=reason,
                    status=result.status,
                    error_code=result.error_code,
                    at=self._clock(),
                )
            )
            return result
        lease = quota_decision.lease if quota_decision is not None else None
        try:
            return await self._dispatch_after_quota(
                registration,
                spec,
                call,
                ctx,
                input_hash=input_hash,
                input_redacted=input_redacted,
                approval_gate=approval_gate,
            )
        finally:
            await self._release_quota(lease)

    async def _acquire_quota(
        self,
        spec: ToolSpec,
        call: ToolCall,
        context: ToolContext,
    ) -> ToolQuotaDecision | None:
        policy = self._quota_policy
        if policy is None:
            return None
        method = getattr(policy, "acquire", None)
        if not callable(method):
            raise TypeError("quota policy must implement acquire()")
        raw = method(spec, context, call=call)
        raw = await _maybe_await(raw)
        if isinstance(raw, ToolQuotaDecision):
            return raw
        if isinstance(raw, bool):
            if raw:
                return ToolQuotaDecision(allowed=True, reason="allowed")
            return ToolQuotaDecision(
                allowed=False,
                error_code="rate_limited",
                reason="rate_limited: quota denied",
            )
        raise TypeError("quota policy must return ToolQuotaDecision or bool")

    async def _release_quota(self, lease: object | None) -> None:
        policy = self._quota_policy
        if policy is None or lease is None:
            return
        method = getattr(policy, "release", None)
        if callable(method):
            await _maybe_await(method(lease))

    async def _dispatch_after_quota(
        self,
        registration: ToolRegistration,
        spec: ToolSpec,
        call: ToolCall,
        ctx: ToolContext,
        *,
        input_hash: str,
        input_redacted: str,
        approval_gate: ToolApprovalLike = None,
    ) -> ToolResult:
        missing = sorted(set(spec.scopes) - set(ctx.scopes))
        if missing:
            await self._emit(
                ToolAuditEvent(
                    call_id=call.id,
                    tool=call.name,
                    actor=ctx.actor,
                    decision=ToolAuditDecision.DENIED,
                    reason=f"missing scopes: {', '.join(missing)}",
                    input_hash=input_hash,
                    input_redacted=input_redacted,
                    error_code="permission_denied",
                    status=ToolResultStatus.OK,
                    at=self._clock(),
                )
            )
            raise PolicyDeniedError(f"tool {call.name!r} requires scopes: {', '.join(missing)}")

        decision = await self._decide(spec, call, ctx)
        if not decision.allowed:
            await self._emit(
                ToolAuditEvent(
                    call_id=call.id,
                    tool=call.name,
                    actor=ctx.actor,
                    decision=ToolAuditDecision.DENIED,
                    reason=decision.reason,
                    input_hash=input_hash,
                    input_redacted=input_redacted,
                    error_code="permission_denied",
                    status=ToolResultStatus.OK,
                    at=self._clock(),
                )
            )
            raise PolicyDeniedError(f"tool {call.name!r}: {decision.reason}")

        gate = approval_gate if approval_gate is not None else self._approval_gate
        grant_store = self._grant_store
        if grant_store is None and gate is not None:
            candidate_store = getattr(gate, "grant_store", None)
            if isinstance(candidate_store, ToolGrantStore):
                grant_store = candidate_store
        grant_id: str | None = None
        grant_used = False
        auto_approved_by: str | None = None
        escalation = self._is_escalation(call, ctx)
        if escalation:
            tracker = self._tracker_for_gate(gate)
            escalation_decision = tracker.acquire(
                call,
                ctx,
                approval_retry=ctx.approval_id is not None,
            )
            if not escalation_decision.allowed:
                reason = escalation_decision.reason or "escalation_limit"
                result = ToolResult(
                    call_id=call.id,
                    name=call.name,
                    ok=False,
                    error=reason,
                    status=ToolResultStatus.OK,
                    error_code="escalation_limit",
                )
                await self._emit(
                    ToolAuditEvent(
                        call_id=call.id,
                        tool=call.name,
                        actor=ctx.actor,
                        decision=ToolAuditDecision.DENIED,
                        reason=reason,
                        input_hash=input_hash,
                        input_redacted=input_redacted,
                        error=reason,
                        status=result.status,
                        error_code=result.error_code,
                        at=self._clock(),
                    )
                )
                return result
        if (
            not escalation
            and grant_store is not None
            and spec.risk is ToolRisk.READ
            and not spec.destructive
        ):
            active_grant = grant_store.find_active(spec, call, ctx)
            if active_grant is not None:
                used_grant = grant_store.record_use(active_grant, ctx)
                grant_id = used_grant.grant_id
                grant_used = True
                auto_approved_by = "grant"

        requires_approval = (
            decision.requires_approval
            if decision.requires_approval is not None
            else spec.requires_approval
        )
        if grant_used:
            requires_approval = False
        if requires_approval:
            if gate is None:
                await self._emit(
                    ToolAuditEvent(
                        call_id=call.id,
                        tool=call.name,
                        actor=ctx.actor,
                        decision=ToolAuditDecision.APPROVAL_REQUIRED,
                        reason="approval required",
                        input_hash=input_hash,
                        input_redacted=input_redacted,
                        error_code="permission_denied",
                        status=ToolResultStatus.OK,
                        at=self._clock(),
                    )
                )
                raise ApprovalRequiredError(
                    f"tool {call.name!r} requires approval",
                    approval_id=ctx.approval_id,
                )
            try:
                approved = await self._gate(gate, spec, call, ctx)
            except ApprovalRequiredError as error:
                await self._emit(
                    ToolAuditEvent(
                        call_id=call.id,
                        tool=call.name,
                        actor=ctx.actor,
                        decision=ToolAuditDecision.APPROVAL_REQUIRED,
                        reason=str(error),
                        input_hash=input_hash,
                        input_redacted=input_redacted,
                        error=str(error),
                        error_code="permission_denied",
                        status=ToolResultStatus.OK,
                        at=self._clock(),
                    )
                )
                raise
            except PolicyDeniedError as error:
                await self._emit(
                    ToolAuditEvent(
                        call_id=call.id,
                        tool=call.name,
                        actor=ctx.actor,
                        decision=ToolAuditDecision.DENIED,
                        reason=str(error),
                        input_hash=input_hash,
                        input_redacted=input_redacted,
                        error=str(error),
                        error_code="permission_denied",
                        status=ToolResultStatus.OK,
                        at=self._clock(),
                    )
                )
                raise
            if not approved:
                await self._emit(
                    ToolAuditEvent(
                        call_id=call.id,
                        tool=call.name,
                        actor=ctx.actor,
                        decision=ToolAuditDecision.APPROVAL_REQUIRED,
                        reason="approval required",
                        input_hash=input_hash,
                        input_redacted=input_redacted,
                        error_code="permission_denied",
                        status=ToolResultStatus.OK,
                        at=self._clock(),
                    )
                )
                raise ApprovalRequiredError(
                    f"tool {call.name!r} requires approval",
                    approval_id=ctx.approval_id,
                )

        # Lookup is intentionally after validation/profile/scopes/policy/
        # approval (and after quota acquisition in execute), before handler:
        # security/approval checks and quota are never bypassed by replays.
        idempotency_key: str | None = None
        if self._idempotency_cache is not None and spec.idempotent:
            idempotency_key = self.idempotency_key(call, ctx)
            cached = self._idempotency_cache.get(idempotency_key)
            if cached is not None:
                replayed = replace(
                    cached,
                    call_id=call.id,
                    name=call.name,
                )
                await self._emit(
                    ToolAuditEvent(
                        call_id=call.id,
                        tool=call.name,
                        actor=ctx.actor,
                        decision=(ToolAuditDecision.OK if replayed.ok else ToolAuditDecision.ERROR),
                        reason="idempotent replay",
                        input_hash=input_hash,
                        input_redacted=input_redacted,
                        output_hash=_payload_hash(replayed.output),
                        error=replayed.error,
                        status=replayed.status,
                        error_code=replayed.error_code,
                        grant_id=grant_id,
                        grant_used=grant_used,
                        auto_approved_by=auto_approved_by,
                        metadata={
                            TOOL_IDEMPOTENT_REPLAY_KEY: True,
                            "idempotent_key": idempotency_key,
                        },
                        at=self._clock(),
                    )
                )
                return replayed

        if registration.handler is None:
            await self._emit(
                ToolAuditEvent(
                    call_id=call.id,
                    tool=call.name,
                    actor=ctx.actor,
                    decision=ToolAuditDecision.ERROR,
                    reason="tool has no executable handler",
                    input_hash=input_hash,
                    input_redacted=input_redacted,
                    error="not executable",
                    error_code="handler_error",
                    status=ToolResultStatus.UNKNOWN,
                    at=self._clock(),
                )
            )
            raise ToolNotExecutableError(f"tool {call.name!r} has no executable handler")
        handler = registration.handler

        async def invoke_handler() -> Any:
            raw_value = await asyncio.to_thread(handler, call, ctx)
            if inspect.isawaitable(raw_value):
                return await raw_value
            return raw_value

        try:
            if spec.timeout_s is None:
                raw = await invoke_handler()
            else:
                try:
                    raw = await asyncio.wait_for(
                        invoke_handler(),
                        timeout=spec.timeout_s,
                    )
                except TimeoutError:
                    timeout_message = f"tool {call.name!r} timeout after {spec.timeout_s}s"
                    result = ToolResult(
                        call_id=call.id,
                        name=call.name,
                        ok=False,
                        error=timeout_message,
                        status=ToolResultStatus.UNKNOWN,
                        error_code="timeout",
                    )
                    await self._emit(
                        ToolAuditEvent(
                            call_id=call.id,
                            tool=call.name,
                            actor=ctx.actor,
                            decision=ToolAuditDecision.ERROR,
                            reason="timeout",
                            input_hash=input_hash,
                            input_redacted=input_redacted,
                            error=timeout_message,
                            error_code=result.error_code,
                            status=result.status,
                            grant_id=grant_id,
                            grant_used=grant_used,
                            auto_approved_by=auto_approved_by,
                            at=self._clock(),
                        )
                    )
                    return result
            result = self._normalize_result(call, raw)
            if not result.ok and result.error_code is None:
                result = replace(result, error_code="handler_error")
        except Exception as error:
            result = ToolResult(
                call_id=call.id,
                name=call.name,
                ok=False,
                error=str(error),
                status=ToolResultStatus.UNKNOWN,
                error_code="handler_error",
            )
            await self._emit(
                ToolAuditEvent(
                    call_id=call.id,
                    tool=call.name,
                    actor=ctx.actor,
                    decision=ToolAuditDecision.ERROR,
                    reason="handler error",
                    input_hash=input_hash,
                    input_redacted=input_redacted,
                    error=str(error),
                    error_code=result.error_code,
                    status=result.status,
                    grant_id=grant_id,
                    grant_used=grant_used,
                    auto_approved_by=auto_approved_by,
                    at=self._clock(),
                )
            )
            return result

        if result.ok and spec.output_schema is not None:
            try:
                validate_tool_output(spec.output_schema, result.output)
            except ToolValidationError as error:
                message = f"invalid output for tool {call.name!r}: {error}"
                result = ToolResult(
                    call_id=call.id,
                    name=call.name,
                    ok=False,
                    error=message,
                    status=ToolResultStatus.UNKNOWN,
                    error_code="invalid_output",
                )
                await self._emit(
                    ToolAuditEvent(
                        call_id=call.id,
                        tool=call.name,
                        actor=ctx.actor,
                        decision=ToolAuditDecision.ERROR,
                        reason="invalid output",
                        input_hash=input_hash,
                        input_redacted=input_redacted,
                        error=message,
                        error_code=result.error_code,
                        status=result.status,
                        grant_id=grant_id,
                        grant_used=grant_used,
                        auto_approved_by=auto_approved_by,
                        at=self._clock(),
                    )
                )
                return result

        await self._emit(
            ToolAuditEvent(
                call_id=call.id,
                tool=call.name,
                actor=ctx.actor,
                decision=ToolAuditDecision.OK if result.ok else ToolAuditDecision.ERROR,
                reason=decision.reason,
                input_hash=input_hash,
                input_redacted=input_redacted,
                output_hash=_payload_hash(result.output),
                error=result.error,
                status=result.status,
                error_code=result.error_code,
                grant_id=grant_id,
                grant_used=grant_used,
                auto_approved_by=auto_approved_by,
                at=self._clock(),
            )
        )
        if (
            idempotency_key is not None
            and self._idempotency_cache is not None
            and result.ok
            and result.status is ToolResultStatus.OK
        ):
            self._idempotency_cache.set(
                idempotency_key,
                result,
                tool=call.name,
            )
        return result

    async def _decide(
        self,
        spec: ToolSpec,
        call: ToolCall,
        context: ToolContext,
    ) -> ToolPolicyDecision:
        policy = self._policy
        if policy is None:
            return ToolPolicyDecision(allowed=True, reason="no policy")
        method = getattr(policy, "decide", None)
        if callable(method):
            raw = _call_flexible(method, spec, call, context)
        else:
            raw = _call_flexible(cast(Callable[..., Any], policy), spec, call, context)
        raw = await _maybe_await(raw)
        if isinstance(raw, ToolPolicyDecision):
            return raw
        if isinstance(raw, bool):
            return ToolPolicyDecision(allowed=raw, reason="allowed" if raw else "denied")
        raise TypeError("tool policy must return ToolPolicyDecision or bool")

    async def _gate(
        self,
        gate: ToolApprovalLike,
        spec: ToolSpec,
        call: ToolCall,
        context: ToolContext,
    ) -> bool:
        if gate is None:
            return False
        method = getattr(gate, "check", None)
        if method is None:
            method = getattr(gate, "is_approved", None)
        if method is None:
            method = getattr(gate, "approve", None)
        if callable(method):
            raw = _call_flexible(method, spec, call, context)
        elif callable(gate):
            raw = _call_flexible(cast(Callable[..., Any], gate), spec, call, context)
        else:
            return bool(gate)
        raw = await _maybe_await(raw)
        return bool(raw)

    def _normalize_result(self, call: ToolCall, raw: Any) -> ToolResult:
        if isinstance(raw, ToolResult):
            return replace(
                raw,
                call_id=raw.call_id or call.id,
                name=raw.name or call.name,
            )
        return ToolResult(call_id=call.id, name=call.name, ok=True, output=raw)

    def _event_fail_closed(self, event: ToolAuditEvent) -> bool:
        try:
            spec = self._registry.get(event.tool).spec
        except ToolNotFoundError:
            return False
        return self._requires_fail_closed_audit(spec)

    async def _emit(
        self,
        event: ToolAuditEvent,
        *,
        fail_closed: bool | None = None,
    ) -> None:
        if fail_closed is None:
            fail_closed = self._event_fail_closed(event)
        index = len(self._audit)
        self._audit.append(event)
        sink = self._audit_sink
        if sink is None:
            return
        try:
            method = getattr(sink, "record", None)
            raw = method(event) if callable(method) else sink(event)
            await _maybe_await(raw)
        except Exception as error:
            error_text = str(error) or error.__class__.__name__
            self._audit_degraded_count += 1
            self._last_audit_error = error_text
            degraded = replace(
                event,
                audit_degraded=True,
                metadata={
                    **event.metadata,
                    TOOL_AUDIT_DEGRADED_KEY: True,
                    "audit_error": error_text,
                },
            )
            if index < len(self._audit):
                self._audit[index] = degraded
            if fail_closed:
                failure_event = ToolAuditEvent(
                    call_id=event.call_id,
                    tool=event.tool,
                    actor=event.actor,
                    decision=ToolAuditDecision.ERROR,
                    reason="audit sink unavailable",
                    input_hash=event.input_hash,
                    input_redacted=event.input_redacted,
                    error=f"audit sink unavailable: {error_text}",
                    status=ToolResultStatus.OK,
                    error_code=TOOL_AUDIT_UNAVAILABLE_ERROR_CODE,
                    audit_degraded=True,
                    metadata={
                        TOOL_AUDIT_DEGRADED_KEY: True,
                        "audit_error": error_text,
                    },
                    at=self._clock(),
                )
                self._audit.append(failure_event)
                raise _AuditUnavailableError(error_text) from error


__all__ = [
    "AUDIT_UNAVAILABLE_ERROR_CODE",
    "DEFAULT_IDEMPOTENCY_MAX_ENTRIES",
    "DEFAULT_IDEMPOTENCY_TTL_S",
    "EntryPointLike",
    "TOOL_IDEMPOTENT_REPLAY_KEY",
    "ToolIdempotencyCache",
    "ToolIdempotencyEntry",
    "TOOL_AUDIT_DEGRADED_KEY",
    "TOOL_AUDIT_UNAVAILABLE",
    "TOOL_AUDIT_UNAVAILABLE_ERROR_CODE",
    "RejectedToolPlugin",
    "ToolApprovalGate",
    "ToolApprovalLike",
    "ToolAuditSink",
    "ToolDispatcher",
    "ToolHandler",
    "ToolPolicy",
    "ToolPolicyLike",
    "ToolRegistration",
    "ToolRegistry",
    "ToolRegistryState",
    "discover_tools",
]
