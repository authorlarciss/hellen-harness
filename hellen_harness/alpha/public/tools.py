"""Контракт tool plugin: манифест, вызов, результат и контекст."""

from __future__ import annotations

import hashlib
import json
import math
import re
from collections.abc import Mapping
from dataclasses import dataclass, field, replace
from datetime import UTC, datetime
from enum import StrEnum
from typing import TYPE_CHECKING, Any, Protocol, runtime_checkable

from hellen_alphabet.psi.contracts.alpha import Actor
from packaging.specifiers import InvalidSpecifier, SpecifierSet

from hellen_harness.alpha.public.model import ContextMode, SessionId

if TYPE_CHECKING:
    from hellen_harness.alpha.public.identity import SessionProfile

#: Версия tool ABI и диапазон, который понимает harness.
TOOL_CONTRACT = "1"
TOOL_CONTRACT_RANGE = ">=1,<2"

#: Entry point group для tool plugins.
TOOL_ENTRY_GROUP = "hellen.tool"

TOOL_NAME_RE = re.compile(r"[a-z][a-z0-9_.-]*")
SCOPE_RE = re.compile(r"[a-z][a-z0-9_.:/-]*")
ARCHIVE_TYPE_NAME_RE = re.compile(r"[a-z][a-z0-9_]*(?:\.[a-z][a-z0-9_]*)+")
ARCHIVE_TYPE_REQUIREMENT_RE = re.compile(
    r"^(?P<name>[a-z][a-z0-9_]*(?:\.[a-z][a-z0-9_]*)+)(?P<spec>.*)$"
)
_ARCHIVE_TYPE_REQUIREMENT_METADATA_KEYS = (
    "requires_archive_types",
    "requiresArchiveTypes",
    "archive_type_requirements",
)


def _normalize_requires_archive_types(value: Any, *, source: str) -> tuple[str, ...]:
    if value is None:
        return ()
    if isinstance(value, (str, bytes, bytearray, Mapping)):
        raise ValueError(f"{source} must be a sequence of archive type requirements")
    try:
        raw_items = tuple(value)
    except TypeError as error:
        raise ValueError(f"{source} must be a sequence of archive type requirements") from error
    normalized: list[str] = []
    seen_names: set[str] = set()
    for item in raw_items:
        if not isinstance(item, str) or not item.strip():
            raise ValueError(f"{source} entries must be non-empty archive type requirement strings")
        text = item.strip()
        match = ARCHIVE_TYPE_REQUIREMENT_RE.fullmatch(text)
        if match is None:
            raise ValueError(
                f"invalid archive type requirement {item!r}: "
                "expected <namespace>.<type>[<specifier>]"
            )
        name = match.group("name")
        spec_text = match.group("spec").strip()
        if name in seen_names:
            raise ValueError(f"duplicate archive type requirement {name!r}")
        if spec_text:
            clauses = [part.strip() for part in spec_text.split(",")]
            if any(not clause for clause in clauses):
                raise ValueError(f"invalid version constraint in archive type requirement {item!r}")
            try:
                SpecifierSet(spec_text)
            except InvalidSpecifier as error:
                raise ValueError(
                    f"invalid version constraint in archive type requirement {item!r}"
                ) from error
        normalized.append(f"{name}{spec_text}")
        seen_names.add(name)
    return tuple(normalized)


def _validate_name(value: str, *, what: str) -> None:
    if not isinstance(value, str) or TOOL_NAME_RE.fullmatch(value) is None:
        raise ValueError(f"{what} name must be a lower-case id, got {value!r}")


def _validate_scopes(scopes: tuple[str, ...]) -> tuple[str, ...]:
    normalized = tuple(scopes)
    for scope in normalized:
        if not isinstance(scope, str) or SCOPE_RE.fullmatch(scope) is None:
            raise ValueError(f"invalid tool scope {scope!r}")
    if len(set(normalized)) != len(normalized):
        raise ValueError("duplicate tool scope")
    return normalized


def _validate_schema(schema: Mapping[str, Any]) -> dict[str, Any]:
    if not isinstance(schema, Mapping):
        raise ValueError("tool input_schema must be an object")
    return dict(schema)


def _validate_output_schema(schema: Mapping[str, Any] | None) -> dict[str, Any] | None:
    if schema is None:
        return None
    if not isinstance(schema, Mapping):
        raise ValueError("tool output_schema must be an object or None")
    return dict(schema)


def _json_safe_annotation_value(value: Any, path: str) -> Any:
    if value is None or isinstance(value, (str, bool, int)):
        return value
    if isinstance(value, float):
        if not math.isfinite(value):
            raise ValueError(f"{path} must contain finite JSON numbers")
        return value
    if isinstance(value, (list, tuple)):
        return [
            _json_safe_annotation_value(item, f"{path}[{index}]")
            for index, item in enumerate(value)
        ]
    if isinstance(value, Mapping):
        normalized: dict[str, Any] = {}
        for key, item in value.items():
            if not isinstance(key, str):
                raise ValueError(f"{path} keys must be strings")
            normalized[key] = _json_safe_annotation_value(item, f"{path}.{key}")
        return normalized
    raise ValueError(f"{path} must be JSON-safe")


def _validate_annotations(annotations: Mapping[str, Any]) -> dict[str, Any]:
    if not isinstance(annotations, Mapping):
        raise ValueError("tool annotations must be an object")
    normalized = _json_safe_annotation_value(dict(annotations), "annotations")
    assert isinstance(normalized, dict)
    return normalized


def _validate_max_result_bytes(value: int | None) -> int | None:
    if value is None:
        return None
    if isinstance(value, bool) or not isinstance(value, int) or value < 1:
        raise ValueError("tool max_result_bytes must be a positive integer or None")
    return value


class ToolRisk(StrEnum):
    """Класс риска инструмента."""

    READ = "read"
    WRITE = "write"
    EXECUTE = "execute"
    NETWORK = "network"


@dataclass(frozen=True, slots=True)
class ToolSpec:
    """Описание одного инструмента внутри tool manifest."""

    name: str
    description: str
    input_schema: dict[str, Any] = field(default_factory=dict)
    risk: ToolRisk = ToolRisk.READ
    requires_approval: bool = False
    scopes: tuple[str, ...] = ()
    timeout_s: float | None = None
    idempotent: bool = False
    description_required: bool = False
    destructive: bool = False
    metadata: dict[str, Any] = field(default_factory=dict)
    output_schema: dict[str, Any] | None = None
    parallel_safe: bool = False
    annotations: dict[str, Any] = field(default_factory=dict)
    max_result_bytes: int | None = None

    def __post_init__(self) -> None:
        _validate_name(self.name, what="tool")
        if not isinstance(self.description, str) or not self.description.strip():
            raise ValueError("tool description must be non-empty")
        object.__setattr__(self, "input_schema", _validate_schema(self.input_schema))
        object.__setattr__(self, "output_schema", _validate_output_schema(self.output_schema))
        if not isinstance(self.parallel_safe, bool):
            raise ValueError("tool parallel_safe must be bool")
        object.__setattr__(self, "annotations", _validate_annotations(self.annotations))
        object.__setattr__(
            self, "max_result_bytes", _validate_max_result_bytes(self.max_result_bytes)
        )
        if not isinstance(self.risk, ToolRisk):
            object.__setattr__(self, "risk", ToolRisk(self.risk))
        if not isinstance(self.requires_approval, bool):
            raise ValueError("tool requires_approval must be bool")
        if not isinstance(self.idempotent, bool):
            raise ValueError("tool idempotent must be bool")
        if not isinstance(self.description_required, bool):
            raise ValueError("tool description_required must be bool")
        if not isinstance(self.destructive, bool):
            raise ValueError("tool destructive must be bool")
        if not isinstance(self.metadata, Mapping):
            raise ValueError("tool metadata must be an object")
        object.__setattr__(self, "metadata", dict(self.metadata))
        object.__setattr__(self, "scopes", _validate_scopes(self.scopes))
        if self.timeout_s is not None:
            if (
                isinstance(self.timeout_s, bool)
                or not isinstance(self.timeout_s, (int, float))
                or not math.isfinite(self.timeout_s)
                or self.timeout_s <= 0
            ):
                raise ValueError("tool timeout_s must be a positive finite number or None")
            object.__setattr__(self, "timeout_s", float(self.timeout_s))


@dataclass(frozen=True, slots=True)
class ToolManifest:
    """Манифест tool plugin.

    Поддерживает две формы:
    - plugin manifest с `tools=(ToolSpec(...), ...)`;
    - прямой single-tool manifest, где поля `name/description/...` описывают
      сам инструмент (для простых плагинов и тестов).
    """

    name: str
    description: str = ""
    input_schema: dict[str, Any] = field(default_factory=dict)
    risk: ToolRisk = ToolRisk.READ
    requires_approval: bool = False
    scopes: tuple[str, ...] = ()
    timeout_s: float | None = None
    idempotent: bool = False
    description_required: bool = False
    destructive: bool = False
    metadata: dict[str, Any] = field(default_factory=dict)
    requires_contract: str = TOOL_CONTRACT_RANGE
    tools: tuple[ToolSpec, ...] = ()
    version: str = "1"
    output_schema: dict[str, Any] | None = None
    parallel_safe: bool = False
    annotations: dict[str, Any] = field(default_factory=dict)
    max_result_bytes: int | None = None
    requires_archive_types: tuple[str, ...] = ()

    def __post_init__(self) -> None:
        _validate_name(self.name, what="tool manifest")
        if not isinstance(self.requires_contract, str) or not self.requires_contract.strip():
            raise ValueError("tool requires_contract must be non-empty")
        if not isinstance(self.metadata, Mapping):
            raise ValueError("tool metadata must be an object")
        metadata = dict(self.metadata)
        object.__setattr__(self, "metadata", metadata)
        raw_requirements: Any = self.requires_archive_types
        if not raw_requirements:
            for key in _ARCHIVE_TYPE_REQUIREMENT_METADATA_KEYS:
                if key in metadata:
                    raw_requirements = metadata[key]
                    break
        object.__setattr__(
            self,
            "requires_archive_types",
            _normalize_requires_archive_types(
                raw_requirements,
                source="tool requires_archive_types",
            ),
        )
        object.__setattr__(self, "output_schema", _validate_output_schema(self.output_schema))
        if not isinstance(self.parallel_safe, bool):
            raise ValueError("tool parallel_safe must be bool")
        object.__setattr__(self, "annotations", _validate_annotations(self.annotations))
        object.__setattr__(
            self, "max_result_bytes", _validate_max_result_bytes(self.max_result_bytes)
        )
        if not isinstance(self.version, str) or not self.version.strip():
            raise ValueError("tool version must be non-empty")
        tools = tuple(self.tools)
        if tools:
            if not isinstance(self.description, str):
                raise ValueError("tool manifest description must be a string")
            for tool in tools:
                if not isinstance(tool, ToolSpec):
                    raise ValueError("tool manifest tools must contain ToolSpec")
            names = [tool.name for tool in tools]
            if len(set(names)) != len(names):
                raise ValueError("duplicate tool name in manifest")
            object.__setattr__(self, "tools", tools)
            return
        # Прямая форма: валидируем поля через ToolSpec.
        spec = ToolSpec(
            name=self.name,
            description=self.description,
            input_schema=self.input_schema,
            risk=self.risk,
            requires_approval=self.requires_approval,
            scopes=self.scopes,
            timeout_s=self.timeout_s,
            idempotent=self.idempotent,
            description_required=self.description_required,
            destructive=self.destructive,
            metadata=self.metadata,
            output_schema=self.output_schema,
            parallel_safe=self.parallel_safe,
            annotations=self.annotations,
            max_result_bytes=self.max_result_bytes,
        )
        object.__setattr__(self, "description", spec.description)
        object.__setattr__(self, "input_schema", spec.input_schema)
        object.__setattr__(self, "risk", spec.risk)
        object.__setattr__(self, "scopes", spec.scopes)
        object.__setattr__(self, "timeout_s", spec.timeout_s)
        object.__setattr__(self, "output_schema", spec.output_schema)
        object.__setattr__(self, "annotations", spec.annotations)
        object.__setattr__(self, "max_result_bytes", spec.max_result_bytes)

    @property
    def specs(self) -> tuple[ToolSpec, ...]:
        """Список инструментов манифеста."""
        if self.tools:
            return self.tools
        return (
            ToolSpec(
                name=self.name,
                description=self.description,
                input_schema=self.input_schema,
                risk=self.risk,
                requires_approval=self.requires_approval,
                scopes=self.scopes,
                timeout_s=self.timeout_s,
                idempotent=self.idempotent,
                description_required=self.description_required,
                destructive=self.destructive,
                metadata=self.metadata,
                output_schema=self.output_schema,
                parallel_safe=self.parallel_safe,
                annotations=self.annotations,
                max_result_bytes=self.max_result_bytes,
            ),
        )


class ToolNotFoundError(LookupError):
    """Инструмент не найден в registry."""

    error_code = "unknown_tool"


class ToolNotExecutableError(RuntimeError):
    """Манифест найден, но handler не зарегистрирован."""

    error_code = "handler_error"


class ToolResultStatus(StrEnum):
    """Статус выполнения tool: полный/частичный/неизвестный результат."""

    OK = "ok"
    PARTIAL = "partial"
    UNKNOWN = "unknown"


#: Алиас для внешнего кода.
ToolStatus = ToolResultStatus


@dataclass(frozen=True, slots=True)
class ToolCall:
    """Запрос на вызов инструмента."""

    id: str
    name: str
    arguments: dict[str, Any] = field(default_factory=dict)
    description: str | None = None

    def __post_init__(self) -> None:
        if not isinstance(self.id, str) or not self.id.strip():
            raise ValueError("tool call id must be non-empty")
        _validate_name(self.name, what="tool call")
        if not isinstance(self.arguments, Mapping):
            raise ValueError("tool call arguments must be an object")
        object.__setattr__(self, "arguments", dict(self.arguments))
        if self.description is not None and not isinstance(self.description, str):
            raise ValueError("tool call description must be a string or None")

    @property
    def call_id(self) -> str:
        return self.id

    @property
    def input_hash(self) -> str:
        canonical = json.dumps(
            self.arguments,
            ensure_ascii=False,
            sort_keys=True,
            separators=(",", ":"),
            default=str,
        )
        return "sha256:" + hashlib.sha256(canonical.encode("utf-8")).hexdigest()


def extract_tool_description(
    arguments: Mapping[str, Any],
) -> tuple[dict[str, Any], str | None]:
    """Вынуть agent description из arguments (не handler-аргумент)."""
    normalized = dict(arguments)
    if "description" not in normalized:
        return normalized, None
    raw = normalized.pop("description")
    return normalized, raw if isinstance(raw, str) else None


def normalize_tool_call_description(call: ToolCall) -> ToolCall:
    """Перенести arguments.description в ToolCall.description и убрать из args."""
    if "description" not in call.arguments:
        return call
    arguments, description = extract_tool_description(call.arguments)
    if call.description is None and description is not None:
        return replace(call, arguments=arguments, description=description)
    return replace(call, arguments=arguments)


@dataclass(frozen=True, slots=True)
class ToolResult:
    """Результат вызова инструмента."""

    call_id: str = ""
    name: str = ""
    ok: bool = True
    output: Any = None
    error: str | None = None
    status: ToolResultStatus = ToolResultStatus.OK
    error_code: str | None = None

    def __post_init__(self) -> None:
        if not isinstance(self.ok, bool):
            raise ValueError("tool result ok must be bool")
        if self.error is not None and not isinstance(self.error, str):
            raise ValueError("tool result error must be a string or None")
        if not isinstance(self.status, ToolResultStatus):
            object.__setattr__(self, "status", ToolResultStatus(self.status))
        if self.error_code is not None and (
            not isinstance(self.error_code, str) or not self.error_code.strip()
        ):
            raise ValueError("tool result error_code must be non-empty string or None")

    @property
    def tool(self) -> str:
        return self.name

    @property
    def success(self) -> bool:
        return self.ok

    @property
    def content(self) -> Any:
        return self.output


@dataclass(frozen=True, slots=True)
class ToolContext:
    """Контекст вызова: актор, scopes, сессия и approval."""

    actor: Actor = Actor.AGENT
    scopes: frozenset[str] = frozenset()
    session_id: SessionId | None = None
    cwd: str | None = None
    role: str | None = None
    project: str | None = None
    context_mode: ContextMode = ContextMode.DYNAMIC
    approval_id: str | None = None
    metadata: dict[str, Any] = field(default_factory=dict)
    allowed_tools: frozenset[str] | None = None
    profile: SessionProfile | None = None
    turn_id: str | None = None
    escalation: bool = False
    justification: str | None = None
    sandbox_mode: str | None = None

    def __post_init__(self) -> None:
        if not isinstance(self.actor, Actor):
            object.__setattr__(self, "actor", Actor(self.actor))
        scopes = tuple(self.scopes)
        object.__setattr__(self, "scopes", frozenset(_validate_scopes(scopes)))
        if self.session_id is not None and not str(self.session_id).strip():
            raise ValueError("tool context session_id must be non-empty or None")
        if self.cwd is not None and not self.cwd.strip():
            raise ValueError("tool context cwd must be non-empty or None")
        if self.role is not None and not self.role.strip():
            raise ValueError("tool context role must be non-empty or None")
        if self.project is not None and not self.project.strip():
            raise ValueError("tool context project must be non-empty or None")
        if not isinstance(self.context_mode, ContextMode):
            object.__setattr__(self, "context_mode", ContextMode(self.context_mode))
        if self.approval_id is not None and not self.approval_id.strip():
            raise ValueError("tool context approval_id must be non-empty or None")
        if self.turn_id is not None and not str(self.turn_id).strip():
            raise ValueError("tool context turn_id must be non-empty or None")
        if not isinstance(self.escalation, bool):
            raise ValueError("tool context escalation must be bool")
        if self.justification is not None and not isinstance(self.justification, str):
            raise ValueError("tool context justification must be string or None")
        if self.sandbox_mode is not None:
            if not isinstance(self.sandbox_mode, str) or not self.sandbox_mode.strip():
                raise ValueError("tool context sandbox_mode must be non-empty or None")
            normalized_mode = self.sandbox_mode.strip().lower().replace("_", "-")
            if normalized_mode not in {
                "read-only",
                "workspace-write",
                "danger-full-access",
            }:
                raise ValueError("tool context sandbox_mode is invalid")
            object.__setattr__(self, "sandbox_mode", normalized_mode)
        if not isinstance(self.metadata, Mapping):
            raise ValueError("tool context metadata must be an object")
        object.__setattr__(self, "metadata", dict(self.metadata))
        if self.allowed_tools is not None:
            raw_allowed = (
                (self.allowed_tools,)
                if isinstance(self.allowed_tools, str)
                else tuple(self.allowed_tools)
            )
            for item in raw_allowed:
                if not isinstance(item, str) or not item.strip():
                    raise ValueError("tool context allowed_tools must contain non-empty strings")
            object.__setattr__(self, "allowed_tools", frozenset(raw_allowed))
        if self.profile is not None:
            from hellen_harness.alpha.public.identity import SessionProfile

            if not isinstance(self.profile, SessionProfile):
                raise ValueError("tool context profile must be SessionProfile or None")


@dataclass(frozen=True, slots=True)
class ToolPolicyDecision:
    """Минимальное решение policy по tool call."""

    allowed: bool
    reason: str = "allowed"
    requires_approval: bool | None = None

    def __post_init__(self) -> None:
        if not isinstance(self.allowed, bool):
            raise ValueError("tool policy decision allowed must be bool")
        if self.requires_approval is not None and not isinstance(self.requires_approval, bool):
            raise ValueError("tool policy requires_approval must be bool or None")


class ToolAuditDecision(StrEnum):
    """Итог попытки tool call для audit-записи."""

    ALLOWED = "allowed"
    OK = "ok"
    DENIED = "denied"
    APPROVAL_REQUIRED = "approval_required"
    ERROR = "error"


@dataclass(frozen=True, slots=True)
class ToolAuditEvent:
    """Минимальная audit-запись tool call."""

    call_id: str
    tool: str
    actor: Actor
    decision: ToolAuditDecision
    reason: str = ""
    input_hash: str = ""
    output_hash: str | None = None
    error: str | None = None
    at: datetime = field(default_factory=lambda: datetime.now(UTC))
    status: ToolResultStatus | None = None
    error_code: str | None = None
    input_redacted: str | None = None
    grant_id: str | None = None
    grant_used: bool = False
    auto_approved_by: str | None = None
    audit_degraded: bool = False
    metadata: dict[str, Any] = field(default_factory=dict)

    def __post_init__(self) -> None:
        if not isinstance(self.decision, ToolAuditDecision):
            object.__setattr__(self, "decision", ToolAuditDecision(self.decision))
        if not isinstance(self.actor, Actor):
            object.__setattr__(self, "actor", Actor(self.actor))
        if self.at.tzinfo is None or self.at.utcoffset() is None:
            raise ValueError("tool audit at must be timezone-aware")
        object.__setattr__(self, "at", self.at.astimezone(UTC))
        if self.status is not None and not isinstance(self.status, ToolResultStatus):
            object.__setattr__(self, "status", ToolResultStatus(self.status))
        if self.error_code is not None and (
            not isinstance(self.error_code, str) or not self.error_code.strip()
        ):
            raise ValueError("tool audit error_code must be non-empty string or None")
        if self.input_redacted is not None and not isinstance(self.input_redacted, str):
            raise ValueError("tool audit input_redacted must be a string or None")
        if self.grant_id is not None and (
            not isinstance(self.grant_id, str) or not self.grant_id.strip()
        ):
            raise ValueError("tool audit grant_id must be non-empty string or None")
        if not isinstance(self.grant_used, bool):
            raise ValueError("tool audit grant_used must be bool")
        if self.auto_approved_by is not None and not isinstance(self.auto_approved_by, str):
            raise ValueError("tool audit auto_approved_by must be string or None")
        if not isinstance(self.audit_degraded, bool):
            raise ValueError("tool audit audit_degraded must be bool")
        if not isinstance(self.metadata, Mapping):
            raise ValueError("tool audit metadata must be an object")
        object.__setattr__(self, "metadata", dict(self.metadata))

    @property
    def used_grant(self) -> bool:
        return self.grant_used

    @property
    def input_preview(self) -> str | None:
        return self.input_redacted

    @property
    def degraded(self) -> bool:
        return self.audit_degraded


@runtime_checkable
class ITool(Protocol):
    """Контракт tool plugin."""

    @property
    def manifest(self) -> ToolManifest: ...

    async def call(
        self,
        arguments: dict[str, Any],
        context: ToolContext,
    ) -> ToolResult: ...


@dataclass(frozen=True, slots=True)
class EchoTool:
    """Встроенный echo-инструмент для тестов tool loop."""

    manifest: ToolManifest = field(
        default_factory=lambda: ToolManifest(
            name="echo",
            description="Echo input text",
            input_schema={
                "type": "object",
                "properties": {"text": {"type": "string"}},
                "required": ["text"],
            },
            risk=ToolRisk.READ,
        )
    )

    async def call(self, arguments: dict[str, Any], context: ToolContext) -> ToolResult:
        text = arguments.get("text")
        if not isinstance(text, str):
            raise ValueError("echo tool requires string 'text' argument")
        return ToolResult(ok=True, output=f"echo: {text}")


#: Алиас для внешнего кода.
ToolPlugin = ITool

__all__ = [
    "EchoTool",
    "ToolResultStatus",
    "ToolStatus",
    "extract_tool_description",
    "normalize_tool_call_description",
    "ITool",
    "SCOPE_RE",
    "TOOL_CONTRACT",
    "TOOL_CONTRACT_RANGE",
    "TOOL_ENTRY_GROUP",
    "TOOL_NAME_RE",
    "ToolAuditDecision",
    "ToolAuditEvent",
    "ToolCall",
    "ToolContext",
    "ToolManifest",
    "ToolNotFoundError",
    "ToolNotExecutableError",
    "ToolPlugin",
    "ToolPolicyDecision",
    "ToolResult",
    "ToolRisk",
    "ToolSpec",
]
