"""Role, profile и model binding: три разные сущности агента.

Role — самоопределение (LAR + личность). Profile — технические
характеристики, видимые агенту. ModelBinding — скрытый backend.
"""

from __future__ import annotations

import re
from collections.abc import Iterable, Mapping
from dataclasses import dataclass, field
from enum import StrEnum
from typing import Any

from hellen_harness.alpha.public.models import ModelManifest, ModelProfile

_ARCHIVE_POLICY_TOKEN_RE = re.compile(r"[a-z0-9][a-z0-9_.:-]*\Z")
_CHARACTER_ID_RE = re.compile(r"[a-z0-9][a-z0-9_.-]*\Z")
_CHARACTER_REF_RE = re.compile(r"[a-z0-9][a-z0-9_.:/-]*\Z")


class ArchiveReadMode(StrEnum):
    """Режим чтения archive-policy персонажа."""

    ALL = "all"
    SHARED_RELATED = "shared_related"
    KIND_FILTER = "kind_filter"


class ArchiveWriteMode(StrEnum):
    """Режим записи archive-policy персонажа."""

    ALL = "all"
    EDIT_OWN = "edit_own"
    APPEND_CLARIFICATION = "append_clarification"
    APPROVAL_ONLY = "approval_only"


ReadMode = ArchiveReadMode
WriteMode = ArchiveWriteMode


def _validate_policy_token(
    value: str,
    *,
    what: str,
    pattern: re.Pattern[str] = _ARCHIVE_POLICY_TOKEN_RE,
) -> str:
    if not isinstance(value, str) or not value:
        raise ValueError(f"{what} must be a non-empty lower-case token")
    if value != value.strip() or any(char.isspace() for char in value):
        raise ValueError(f"{what} must not contain whitespace")
    if "*" in value or "?" in value:
        raise ValueError(f"{what} must not contain wildcards")
    if value != value.lower():
        raise ValueError(f"{what} must be lower-case")
    if pattern.fullmatch(value) is None:
        raise ValueError(f"{what} has invalid characters: {value!r}")
    return value


def _normalize_policy_tokens(
    values: Iterable[str],
    *,
    what: str,
) -> tuple[str, ...]:
    if isinstance(values, (str, bytes, bytearray, Mapping)) or not isinstance(values, Iterable):
        raise ValueError(f"{what} must be an iterable of lower-case tokens")
    result: list[str] = []
    seen: set[str] = set()
    for item in values:
        token = _validate_policy_token(item, what=what)
        if token in seen:
            raise ValueError(f"{what} contains duplicate value {token!r}")
        seen.add(token)
        result.append(token)
    return tuple(result)


@dataclass(frozen=True, slots=True)
class ArchiveAccessPolicy:
    """Archive/kind ACL policy персонажа (alpha shared/related/kind-filter slice).

    Empty ``allowed_archive_ids`` / ``allowed_kinds`` means no restriction (all).
    """

    character_id: str | None = None
    character_ref: str | None = None
    allowed_archive_ids: tuple[str, ...] = ()
    allowed_kinds: tuple[str, ...] = ()
    read_mode: ArchiveReadMode = ArchiveReadMode.ALL
    write_mode: ArchiveWriteMode = ArchiveWriteMode.ALL

    def __post_init__(self) -> None:
        if self.character_id is not None:
            object.__setattr__(
                self,
                "character_id",
                _validate_policy_token(
                    self.character_id,
                    what="archive policy character_id",
                    pattern=_CHARACTER_ID_RE,
                ),
            )
        if self.character_ref is not None:
            object.__setattr__(
                self,
                "character_ref",
                _validate_policy_token(
                    self.character_ref,
                    what="archive policy character_ref",
                    pattern=_CHARACTER_REF_RE,
                ),
            )
        object.__setattr__(
            self,
            "allowed_archive_ids",
            _normalize_policy_tokens(
                self.allowed_archive_ids,
                what="allowed_archive_ids",
            ),
        )
        object.__setattr__(
            self,
            "allowed_kinds",
            _normalize_policy_tokens(
                self.allowed_kinds,
                what="allowed_kinds",
            ),
        )
        if not isinstance(self.read_mode, ArchiveReadMode):
            try:
                object.__setattr__(self, "read_mode", ArchiveReadMode(self.read_mode))
            except ValueError as error:
                raise ValueError(f"invalid read_mode: {self.read_mode!r}") from error
        if not isinstance(self.write_mode, ArchiveWriteMode):
            try:
                object.__setattr__(self, "write_mode", ArchiveWriteMode(self.write_mode))
            except ValueError as error:
                raise ValueError(f"invalid write_mode: {self.write_mode!r}") from error

    def to_dict(self) -> dict[str, Any]:
        return {
            "character_id": self.character_id,
            "character_ref": self.character_ref,
            "allowed_archive_ids": list(self.allowed_archive_ids),
            "allowed_kinds": list(self.allowed_kinds),
            "read_mode": self.read_mode.value,
            "write_mode": self.write_mode.value,
        }

    @classmethod
    def from_dict(cls, data: Mapping[str, Any]) -> ArchiveAccessPolicy:
        if not isinstance(data, Mapping):
            raise ValueError("archive policy must be an object")
        allowed = {
            "character_id",
            "character_ref",
            "allowed_archive_ids",
            "allowed_kinds",
            "read_mode",
            "write_mode",
        }
        unknown = set(data) - allowed
        if unknown:
            raise ValueError(f"unknown archive policy field(s): {', '.join(sorted(unknown))}")
        return cls(
            character_id=data.get("character_id"),
            character_ref=data.get("character_ref"),
            allowed_archive_ids=data.get("allowed_archive_ids", ()),
            allowed_kinds=data.get("allowed_kinds", ()),
            read_mode=data.get("read_mode", ArchiveReadMode.ALL),
            write_mode=data.get("write_mode", ArchiveWriteMode.ALL),
        )


def session_profile_to_data(profile: SessionProfile) -> dict[str, Any]:
    data: dict[str, Any] = {
        "tools": list(profile.tools),
        "capabilities": list(profile.capabilities),
        "context_limit": profile.context_limit,
        "architecture": profile.architecture,
        "workspace_scope": profile.workspace_scope,
        "max_depth": profile.max_depth,
    }
    if profile.archive_policy is not None:
        data["archive_policy"] = profile.archive_policy.to_dict()
    return data


def session_profile_from_data(data: Mapping[str, Any]) -> SessionProfile:
    if not isinstance(data, Mapping):
        raise ValueError("session profile must be an object")
    payload = dict(data)
    raw_policy = payload.get("archive_policy")
    if raw_policy is not None and not isinstance(raw_policy, ArchiveAccessPolicy):
        payload["archive_policy"] = ArchiveAccessPolicy.from_dict(raw_policy)
    return SessionProfile(**payload)


@dataclass(frozen=True, slots=True)
class LarSettings:
    """LAR как фундамент роли; параметры хранятся в role, не в model."""

    protocol: str = "LAR"
    enabled: bool = True
    allowed_commands: tuple[str, ...] = ()
    base: str = ""

    def __post_init__(self) -> None:
        if not self.protocol.strip():
            raise ValueError("LAR protocol must be non-empty")
        if not isinstance(self.enabled, bool):
            raise ValueError("LAR enabled must be a boolean")
        object.__setattr__(
            self,
            "allowed_commands",
            tuple(command.strip() for command in self.allowed_commands),
        )
        if any(not command for command in self.allowed_commands):
            raise ValueError("LAR command must be non-empty")


@dataclass(frozen=True, slots=True)
class AgentRole:
    """Самоопределение агента: LAR + личность; без model/provider."""

    id: str
    lar: LarSettings = field(default_factory=LarSettings)
    persona: str = ""
    instructions: str = ""
    title: str = ""
    version: str = "1"
    archive_policy: ArchiveAccessPolicy | None = None

    def __post_init__(self) -> None:
        if not self.id.strip():
            raise ValueError("role id must be non-empty")
        if not isinstance(self.lar, LarSettings):
            raise ValueError("role lar must be LarSettings")
        if not self.version.strip():
            raise ValueError("role version must be non-empty")
        if self.archive_policy is not None and not isinstance(
            self.archive_policy, ArchiveAccessPolicy
        ):
            raise ValueError("role archive_policy must be ArchiveAccessPolicy or None")


@dataclass(frozen=True, slots=True)
class SessionProfile:
    """Технические характеристики сессии, видимые агенту.

    Не содержит provider/model/credentials: только tools, capabilities,
    context limit, архитектура и scope.
    """

    tools: tuple[str, ...] = ()
    capabilities: tuple[str, ...] = ()
    context_limit: int | None = None
    architecture: str = ""
    workspace_scope: str | None = None
    max_depth: int | None = None
    archive_policy: ArchiveAccessPolicy | None = None

    def __post_init__(self) -> None:
        object.__setattr__(self, "tools", tuple(self.tools))
        object.__setattr__(self, "capabilities", tuple(self.capabilities))
        if any(not tool.strip() for tool in self.tools):
            raise ValueError("tool name must be non-empty")
        if any(not capability.strip() for capability in self.capabilities):
            raise ValueError("capability must be non-empty")
        if self.context_limit is not None and (
            isinstance(self.context_limit, bool)
            or not isinstance(self.context_limit, int)
            or self.context_limit < 1
        ):
            raise ValueError("context_limit must be a positive integer or None")
        if self.max_depth is not None and (
            isinstance(self.max_depth, bool)
            or not isinstance(self.max_depth, int)
            or self.max_depth < 0
        ):
            raise ValueError("max_depth must be a non-negative integer or None")
        if self.archive_policy is not None and not isinstance(
            self.archive_policy, ArchiveAccessPolicy
        ):
            raise ValueError("archive_policy must be ArchiveAccessPolicy or None")


@dataclass(frozen=True, slots=True)
class ModelBinding:
    """Сменяемый backend; не попадает в prompt/role/profile."""

    provider: str
    model: str
    params: dict[str, object] = field(default_factory=dict)
    credential_ref: str | None = None
    profile: ModelProfile | None = None

    def __post_init__(self) -> None:
        if not self.provider.strip():
            raise ValueError("model provider must be non-empty")
        if not self.model.strip():
            raise ValueError("model name must be non-empty")
        if self.credential_ref is not None and not self.credential_ref.strip():
            raise ValueError("credential_ref must be non-empty or None")
        if self.profile is not None and (
            self.profile.provider_id != self.provider or self.profile.model != self.model
        ):
            raise ValueError("model binding profile must match provider/model")
        object.__setattr__(self, "params", dict(self.params))

    @classmethod
    def from_manifest(
        cls,
        manifest: ModelManifest,
        *,
        params: dict[str, object] | None = None,
        credential_ref: str | None = None,
    ) -> ModelBinding:
        return cls(
            provider=manifest.provider_id,
            model=manifest.model,
            params=dict(params or {}),
            credential_ref=credential_ref,
            profile=manifest.profile,
        )


__all__ = [
    "AgentRole",
    "ArchiveAccessPolicy",
    "ArchiveReadMode",
    "ArchiveWriteMode",
    "LarSettings",
    "ModelBinding",
    "ReadMode",
    "SessionProfile",
    "WriteMode",
    "session_profile_from_data",
    "session_profile_to_data",
]
