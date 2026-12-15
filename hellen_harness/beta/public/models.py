"""Model plugin registry: discovery по `hellen.model` и contract gate."""

from __future__ import annotations

from collections.abc import Iterable, Mapping
from dataclasses import dataclass
from importlib.metadata import EntryPoint, entry_points
from typing import Any, Protocol

from hellen_harness.psi.contracts.alpha import (
    MODEL_CONTRACT,
    MODEL_ENTRY_GROUP,
    IModelProvider,
    ModelManifest,
    ModelNotExecutableError,
    ModelNotFoundError,
)


class ModelEntryPointLike(Protocol):
    @property
    def name(self) -> str: ...

    @property
    def group(self) -> str: ...

    def load(self) -> Any: ...


@dataclass(frozen=True, slots=True)
class RejectedModelPlugin:
    name: str
    reason: str


@dataclass(frozen=True, slots=True)
class ModelRegistration:
    plugin_name: str
    manifest: ModelManifest
    provider: IModelProvider | None = None

    @property
    def key(self) -> str:
        return self.manifest.key

    @property
    def name(self) -> str:
        return self.manifest.key


@dataclass(frozen=True, slots=True)
class ModelRegistryState:
    available: tuple[ModelRegistration, ...]
    rejected: tuple[RejectedModelPlugin, ...]


def _installed_points() -> list[EntryPoint]:
    return list(entry_points(group=MODEL_ENTRY_GROUP))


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


def _has_provider_methods(loaded: Any) -> bool:
    return any(
        callable(getattr(loaded, name, None))
        for name in ("complete", "respond", "stream", "count_tokens")
    )


def _manifest_from_mapping(data: Mapping[str, Any]) -> ModelManifest:
    allowed = {
        "provider_id",
        "model",
        "capabilities",
        "context_window",
        "max_output",
        "tools",
        "vision",
        "usage",
        "tokenizer",
        "requires_contract",
        "version",
        "description",
    }
    return ModelManifest(**{key: value for key, value in data.items() if key in allowed})


def _resolve_plugin(
    loaded: Any,
    plugin_name: str,
) -> tuple[ModelManifest, IModelProvider | None] | RejectedModelPlugin:
    if isinstance(loaded, ModelManifest):
        return loaded, None
    if isinstance(loaded, Mapping):
        try:
            return _manifest_from_mapping(loaded), None
        except (TypeError, ValueError) as error:
            return RejectedModelPlugin(plugin_name, f"invalid manifest: {error}")
    manifest_attr = getattr(loaded, "manifest", None)
    if manifest_attr is not None:
        manifest_obj: Any = manifest_attr() if callable(manifest_attr) else manifest_attr
        if isinstance(manifest_obj, ModelManifest):
            provider = loaded if _has_provider_methods(loaded) else None
            return manifest_obj, provider
        return RejectedModelPlugin(plugin_name, "manifest property must return ModelManifest")
    if callable(loaded):
        try:
            produced = loaded()
        except Exception as error:  # плагин не должен ронять продукт
            return RejectedModelPlugin(plugin_name, f"factory failed: {error!r}")
        return _resolve_plugin(produced, plugin_name)
    return RejectedModelPlugin(plugin_name, "entry point must provide ModelManifest or provider")


def discover_models(
    entry_points_iter: Iterable[ModelEntryPointLike] | None = None,
    *,
    core_contract: str = MODEL_CONTRACT,
    builtins: Iterable[Any] = (),
) -> ModelRegistryState:
    """Найти model plugins в group `hellen.model` и проверить contract gate."""
    points = list(entry_points_iter) if entry_points_iter is not None else _installed_points()
    registrations: list[ModelRegistration] = []
    rejected: list[RejectedModelPlugin] = []
    seen_models: set[tuple[str, str]] = set()
    seen_points: set[str] = set()

    def add(loaded: Any, plugin_name: str) -> None:
        resolved = _resolve_plugin(loaded, plugin_name)
        if isinstance(resolved, RejectedModelPlugin):
            rejected.append(resolved)
            return
        manifest, provider = resolved
        contract_error = _contract_error(manifest.requires_contract, core_contract)
        if contract_error is not None:
            rejected.append(RejectedModelPlugin(plugin_name, contract_error))
            return
        key = (manifest.provider_id, manifest.model)
        if key in seen_models:
            rejected.append(RejectedModelPlugin(plugin_name, "duplicate model"))
            return
        seen_models.add(key)
        registrations.append(
            ModelRegistration(plugin_name=plugin_name, manifest=manifest, provider=provider)
        )

    for builtin in builtins:
        if isinstance(builtin, ModelManifest):
            plugin_name = builtin.provider_id
        else:
            manifest_attr = getattr(builtin, "manifest", None)
            plugin_name = (
                manifest_attr.provider_id
                if isinstance(manifest_attr, ModelManifest)
                else str(getattr(builtin, "provider_id", "builtin"))
            )
        add(builtin, plugin_name)

    for point in points:
        if point.group != MODEL_ENTRY_GROUP:
            continue
        if point.name in seen_points:
            rejected.append(RejectedModelPlugin(point.name, "duplicate entry point"))
            continue
        seen_points.add(point.name)
        try:
            loaded = point.load()
        except Exception as error:  # pragma: no cover - плагин не должен ронять продукт
            rejected.append(RejectedModelPlugin(point.name, f"import failed: {error!r}"))
            continue
        add(loaded, point.name)

    registrations.sort(key=lambda item: item.manifest.key)
    rejected.sort(key=lambda item: (item.name, item.reason))
    return ModelRegistryState(tuple(registrations), tuple(rejected))


class ModelRegistry:
    """Реестр model plugins, найденных через `hellen.model` + builtins."""

    def __init__(
        self,
        entry_points_iter: Iterable[ModelEntryPointLike] | None = None,
        *,
        core_contract: str = MODEL_CONTRACT,
        builtins: Iterable[Any] = (),
    ) -> None:
        self._state = discover_models(
            entry_points_iter,
            core_contract=core_contract,
            builtins=builtins,
        )
        self._by_key = {
            (item.manifest.provider_id, item.manifest.model): item for item in self._state.available
        }

    @property
    def available(self) -> tuple[ModelRegistration, ...]:
        return self._state.available

    @property
    def rejected(self) -> tuple[RejectedModelPlugin, ...]:
        return self._state.rejected

    @property
    def models(self) -> tuple[ModelManifest, ...]:
        return tuple(item.manifest for item in self._state.available)

    def list_models(self) -> tuple[ModelManifest, ...]:
        return self.models

    def get(self, provider_id: str, model: str | None = None) -> ModelRegistration:
        if model is not None:
            return self._get_exact(provider_id, model)
        if "/" in provider_id:
            provider, model_name = provider_id.split("/", 1)
            return self._get_exact(provider, model_name)
        matches = [
            item for item in self._state.available if item.manifest.provider_id == provider_id
        ]
        if len(matches) == 1:
            return matches[0]
        if len(matches) > 1:
            raise ModelNotFoundError(
                f"model provider {provider_id!r} has multiple models; specify model"
            )
        reasons = {item.name: item.reason for item in self._state.rejected}
        if provider_id in reasons:
            raise ModelNotFoundError(
                f"model plugin {provider_id!r} rejected: {reasons[provider_id]}"
            )
        raise ModelNotFoundError(f"model {provider_id!r} not found")

    def find(self, provider_id: str, model: str | None = None) -> ModelRegistration | None:
        try:
            return self.get(provider_id, model)
        except ModelNotFoundError:
            return None

    def provider(self, provider_id: str, model: str | None = None) -> IModelProvider:
        registration = self.get(provider_id, model)
        if registration.provider is None:
            raise ModelNotExecutableError(f"model {registration.key!r} has no executable provider")
        return registration.provider

    def _get_exact(self, provider_id: str, model: str) -> ModelRegistration:
        try:
            return self._by_key[(provider_id, model)]
        except KeyError as error:
            reasons = {item.name: item.reason for item in self._state.rejected}
            if provider_id in reasons:
                raise ModelNotFoundError(
                    f"model plugin {provider_id!r} rejected: {reasons[provider_id]}"
                ) from error
            raise ModelNotFoundError(f"model {provider_id!r}/{model!r} not found") from error

    def __contains__(self, key: object) -> bool:
        if isinstance(key, str):
            if "/" in key:
                provider_id, model = key.split("/", 1)
                return (provider_id, model) in self._by_key
            return any(item.manifest.provider_id == key for item in self._state.available)
        return False

    def __len__(self) -> int:
        return len(self._by_key)


__all__ = [
    "ModelEntryPointLike",
    "ModelRegistration",
    "ModelRegistry",
    "ModelRegistryState",
    "RejectedModelPlugin",
    "discover_models",
]
