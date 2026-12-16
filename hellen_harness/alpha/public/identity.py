"""Role, profile и model binding: три разные сущности агента.

Role — самоопределение (LAR + личность). Profile — технические
характеристики, видимые агенту. ModelBinding — скрытый backend.
"""

from __future__ import annotations

from dataclasses import dataclass, field

from hellen_harness.alpha.public.models import ModelManifest, ModelProfile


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

    def __post_init__(self) -> None:
        if not self.id.strip():
            raise ValueError("role id must be non-empty")
        if not isinstance(self.lar, LarSettings):
            raise ValueError("role lar must be LarSettings")
        if not self.version.strip():
            raise ValueError("role version must be non-empty")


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


__all__ = ["AgentRole", "LarSettings", "ModelBinding", "SessionProfile"]
