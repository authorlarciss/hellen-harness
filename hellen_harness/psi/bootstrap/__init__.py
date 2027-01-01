"""Сборка рантайма: archive sessions + модель ролей + сервисы."""

from __future__ import annotations

import inspect
from collections.abc import Callable, Iterable, Mapping, Sequence
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

from hellen_agora.psi.contracts.beta import ArchiveEngine, ArchiveTypeRegistry
from hellen_agora.psi.contracts.delta import StorageAdapter
from hellen_storage.psi.contracts.alpha import IBlobStore
from hellen_storage.psi.contracts.delta import StorageResolver

from hellen_harness.alpha.public.archive_type import manifest
from hellen_harness.alpha.public.models import EchoModelProvider
from hellen_harness.alpha.public.tools import EchoTool
from hellen_harness.beta.public.approval_gate import HarnessApprovalGate
from hellen_harness.beta.public.approvals import ApprovalRepository
from hellen_harness.beta.public.archive_log import ArchiveSessionLog
from hellen_harness.beta.public.archive_sessions import ArchiveSessionStore
from hellen_harness.beta.public.browser import BrowserTool
from hellen_harness.beta.public.builtin_tools import (
    ArchiveTool,
    ImageEditTool,
    ImageReadTool,
    ShellExecTool,
    WebSearchTool,
    WorkspaceTool,
)
from hellen_harness.beta.public.compactions import CompactionCheckpointRepository
from hellen_harness.beta.public.context_config import ContextConfigRepository
from hellen_harness.beta.public.desktop import DesktopBackend, DesktopTool
from hellen_harness.beta.public.line_state import LineStateRepository
from hellen_harness.beta.public.lsp import LspQueryTool, LspServerConfig
from hellen_harness.beta.public.mcp import McpToolAdapter
from hellen_harness.beta.public.models import ModelRegistry
from hellen_harness.beta.public.orchestration import (
    DEFAULT_MAX_AGENT_DEPTH,
    AgentOrchestrator,
)
from hellen_harness.beta.public.participant_invoke import ParticipantInvokeTool
from hellen_harness.beta.public.policy import PolicyEngine
from hellen_harness.beta.public.range_summaries import RangeSummaryService
from hellen_harness.beta.public.roles import RoleRepository
from hellen_harness.beta.public.sandbox import (
    DEFAULT_RLIMITS,
    SandboxBackend,
    SandboxMode,
    SandboxRlimits,
    coerce_sandbox_mode,
)
from hellen_harness.beta.public.sessions import SessionService
from hellen_harness.beta.public.shell_jobs import JobManager, ShellJobsTool
from hellen_harness.beta.public.summaries import SummaryRepository
from hellen_harness.beta.public.tool_description import ToolDescriptionGenerator
from hellen_harness.beta.public.tool_loop import (
    DEFAULT_MAX_RESULT_TOKENS,
    ToolLoop,
    ToolSpillSink,
)
from hellen_harness.beta.public.tools import ToolAuditSink, ToolDispatcher, ToolRegistry
from hellen_harness.beta.public.usage import UsageRepository
from hellen_harness.beta.public.web_tools import WebFetchPolicy, WebFetchTool
from hellen_harness.delta.public import AgentResolver, IResponder, ISessionLeaseBackend
from hellen_harness.psi.contracts.alpha import (
    DynSummaryGenerator,
    ImageBackend,
    IModelProvider,
    ParticipantInvocation,
    ParticipantInvoker,
    WebSearchProvider,
)
from hellen_harness.psi.contracts.gamma import main as _cli_main
from hellen_harness.psi.core import AgentRuntime


def _clock() -> datetime:
    return datetime.now(UTC)


async def build_runtime(
    ledger_root: Path | str,
    model_root: Path | str,
    *,
    responder: IResponder | None = None,
    lease_backend: ISessionLeaseBackend | None = None,
    archive_engine: ArchiveEngine | None = None,
    model_provider: IModelProvider | None = None,
    tool_dispatcher: ToolDispatcher | ToolRegistry | None = None,
    tool_loop: ToolLoop | None = None,
    discover_plugins: bool = False,
    model_registry: ModelRegistry | None = None,
    tool_registry: ToolRegistry | None = None,
    available_archive_types: Mapping[str, str] | Iterable[str] | None = None,
    blob_store: IBlobStore | None = None,
    image_backend: ImageBackend | None = None,
    backend: ImageBackend | None = None,
    shell_sandbox: SandboxBackend | None = None,
    shell_root: Path | str | None = None,
    job_manager: JobManager | None = None,
    sandbox: SandboxBackend | None = None,
    shell_sandbox_mode: SandboxMode | str | None = None,
    sandbox_mode: SandboxMode | str | None = None,
    shell_allow_danger_full_access: bool = False,
    allow_danger_full_access: bool = False,
    shell_rlimits: SandboxRlimits | Mapping[str, Any] | None = None,
    sandbox_rlimits: SandboxRlimits | Mapping[str, Any] | None = None,
    dyn_generator: DynSummaryGenerator | Callable[..., Any] | None = None,
    dyn_summary_generator: DynSummaryGenerator | Callable[..., Any] | None = None,
    dyn_generator_timeout_s: float | None = None,
    dyn_generator_timeout: float | None = None,
    dyn_summary_timeout_s: float | None = None,
    dyn_summary_generator_timeout_s: float | None = None,
    mcp_adapters: Sequence[McpToolAdapter] = (),
    browser_tool: BrowserTool | None = None,
    desktop_backend: DesktopBackend | None = None,
    max_agent_depth: int | None = DEFAULT_MAX_AGENT_DEPTH,
    description_generator: ToolDescriptionGenerator | None = None,
    max_result_tokens: int | None = DEFAULT_MAX_RESULT_TOKENS,
    web_search_provider: WebSearchProvider | None = None,
    web_fetch_tool: WebFetchTool | None = None,
    web_fetch_allowed_hosts: Sequence[str] | None = None,
    web_fetch_blocked_hosts: Sequence[str] | None = None,
    audit_sink: ToolAuditSink | None = None,
    spill_sink: ToolSpillSink | Any | None = None,
    spill_provider: ToolSpillSink | Any | None = None,
    participant_invoker: ParticipantInvoker | Callable[[ParticipantInvocation], Any] | None = None,
    participant_invoke_requires_approval: bool = True,
    lsp_server: LspServerConfig | Mapping[str, Any] | LspQueryTool | None = None,
    lsp_config: LspServerConfig | Mapping[str, Any] | None = None,
    lsp_tool: LspQueryTool | None = None,
    lsp: LspServerConfig | Mapping[str, Any] | LspQueryTool | None = None,
    clock: Callable[[], datetime] = _clock,
) -> AgentRuntime:
    """Собрать рантайм; схема ролей дополняется при первом запуске."""
    if image_backend is not None and backend is not None and image_backend is not backend:
        raise ValueError("pass image_backend or backend, not both")
    if spill_sink is not None and spill_provider is not None:
        raise ValueError("pass spill_sink or spill_provider, not both")
    resolved_spill_sink = spill_sink if spill_sink is not None else spill_provider
    if shell_sandbox is not None and sandbox is not None:
        raise ValueError("pass shell_sandbox or sandbox, not both")
    if (
        shell_sandbox_mode is not None
        and sandbox_mode is not None
        and coerce_sandbox_mode(shell_sandbox_mode) is not coerce_sandbox_mode(sandbox_mode)
    ):
        raise ValueError("pass shell_sandbox_mode or sandbox_mode, not both")
    resolved_shell_mode = coerce_sandbox_mode(
        shell_sandbox_mode
        if shell_sandbox_mode is not None
        else sandbox_mode
        if sandbox_mode is not None
        else SandboxMode.WORKSPACE_WRITE
    )
    resolved_allow_danger = bool(shell_allow_danger_full_access or allow_danger_full_access)
    if shell_rlimits is not None and sandbox_rlimits is not None:
        raise ValueError("pass shell_rlimits or sandbox_rlimits, not both")
    resolved_shell_rlimits = SandboxRlimits.coerce(
        shell_rlimits if shell_rlimits is not None else sandbox_rlimits,
        default=DEFAULT_RLIMITS,
    )
    resolved_shell_sandbox = shell_sandbox if shell_sandbox is not None else sandbox
    resolved_image_backend = image_backend if image_backend is not None else backend
    resolved_mcp_adapters = tuple(mcp_adapters)
    if lsp is not None:
        if any(item is not None for item in (lsp_tool, lsp_server, lsp_config)):
            raise ValueError("pass lsp or lsp_tool/lsp_server/lsp_config, not both")
        lsp_server = lsp
    if lsp_tool is not None and (lsp_server is not None or lsp_config is not None):
        raise ValueError("pass lsp_tool or lsp_server/lsp_config, not both")
    if lsp_server is not None and lsp_config is not None:
        raise ValueError("pass lsp_server or lsp_config, not both")
    resolved_lsp_tool = lsp_tool
    if resolved_lsp_tool is None:
        raw_lsp = lsp_server if lsp_server is not None else lsp_config
        if isinstance(raw_lsp, LspQueryTool):
            resolved_lsp_tool = raw_lsp
        elif raw_lsp is not None:
            resolved_lsp_tool = LspQueryTool(raw_lsp)
    resolved_web_fetch_tool = web_fetch_tool
    if resolved_web_fetch_tool is None and web_fetch_allowed_hosts is not None:
        resolved_web_fetch_tool = WebFetchTool(
            blocked_hosts=(
                tuple(web_fetch_blocked_hosts) if web_fetch_blocked_hosts is not None else None
            ),
        )
    web_fetch_policy: WebFetchPolicy | None = None
    if resolved_web_fetch_tool is not None:
        effective_allowed_hosts = web_fetch_allowed_hosts
        if effective_allowed_hosts is None:
            effective_allowed_hosts = resolved_web_fetch_tool.allowed_hosts
        effective_blocked_hosts = web_fetch_blocked_hosts
        if effective_blocked_hosts is None:
            effective_blocked_hosts = resolved_web_fetch_tool.blocked_hosts
        web_fetch_policy = WebFetchPolicy(
            effective_allowed_hosts,
            blocked_hosts=effective_blocked_hosts,
            allowed_schemes=resolved_web_fetch_tool.allowed_schemes,
            tool=resolved_web_fetch_tool,
        )
    image_tool_enabled = blob_store is not None
    resolver_storage = StorageResolver()
    storage = resolver_storage.make_json_storage(model_root)
    session_storage = resolver_storage.make_json_storage(ledger_root)
    if archive_engine is None:
        archive_registry = ArchiveTypeRegistry(builtins=[manifest()])
        archive_engine = ArchiveEngine(archive_registry, StorageAdapter(session_storage))
    archive_store = ArchiveSessionStore(archive_engine, clock=clock)
    await archive_store.ensure_schema()
    session_log = ArchiveSessionLog(archive_store, clock=clock, lease_backend=lease_backend)
    roles = RoleRepository(storage, clock=clock)
    await roles.ensure_schema()
    approvals = ApprovalRepository(storage, clock=clock)
    await approvals.ensure_schema()
    usage = UsageRepository(storage, clock=clock)
    await usage.ensure_schema()
    context = ContextConfigRepository(storage, clock=clock)
    await context.ensure_schema()
    line_state = LineStateRepository(storage, clock=clock)
    await line_state.ensure_schema()
    summaries = SummaryRepository(storage, clock=clock)
    await summaries.ensure_schema()
    compactions = CompactionCheckpointRepository(storage, clock=clock)
    await compactions.ensure_schema()
    policy = PolicyEngine(roles)
    resolver = AgentResolver()
    plugin_mode = (
        discover_plugins
        or model_provider is not None
        or model_registry is not None
        or tool_dispatcher is not None
        or tool_registry is not None
        or tool_loop is not None
        or image_tool_enabled
        or resolved_shell_sandbox is not None
        or job_manager is not None
        or bool(resolved_mcp_adapters)
        or browser_tool is not None
        or desktop_backend is not None
        or description_generator is not None
        or web_search_provider is not None
        or audit_sink is not None
        or resolved_spill_sink is not None
        or participant_invoker is not None
        or resolved_lsp_tool is not None
        or resolved_web_fetch_tool is not None
        or available_archive_types is not None
    )

    def _builtin_tools() -> list[object]:
        builtins: list[object] = [
            EchoTool(),
            ArchiveTool(archive_engine),
            WorkspaceTool(),
        ]
        if blob_store is not None:
            builtins.append(ImageReadTool(blob_store))
        if blob_store is not None and resolved_image_backend is not None:
            builtins.append(ImageEditTool(blob_store, resolved_image_backend))
        if resolved_shell_sandbox is not None:
            builtins.append(
                ShellExecTool(
                    shell_root,
                    sandbox=resolved_shell_sandbox,
                    mode=resolved_shell_mode,
                    allow_danger_full_access=resolved_allow_danger,
                    rlimits=resolved_shell_rlimits,
                )
            )
        if job_manager is not None:
            builtins.append(ShellJobsTool(job_manager))
        elif resolved_shell_sandbox is not None:
            builtins.append(
                ShellJobsTool(
                    sandbox=resolved_shell_sandbox,
                    root=shell_root,
                    mode=resolved_shell_mode,
                    allow_danger_full_access=resolved_allow_danger,
                    rlimits=resolved_shell_rlimits,
                )
            )
        if web_search_provider is not None:
            builtins.append(WebSearchTool(web_search_provider))
        if resolved_web_fetch_tool is not None:
            builtins.append(resolved_web_fetch_tool)
        if resolved_mcp_adapters:
            builtins.extend(resolved_mcp_adapters)
        if browser_tool is not None:
            builtins.append(browser_tool)
        if desktop_backend is not None:
            builtins.append(DesktopTool(desktop_backend, blob_store=blob_store))
        if participant_invoker is not None:
            builtins.append(
                ParticipantInvokeTool(
                    participant_invoker,
                    requires_approval=participant_invoke_requires_approval,
                )
            )
        if resolved_lsp_tool is not None:
            builtins.append(resolved_lsp_tool)
        return builtins

    using_registry_override = (
        isinstance(tool_dispatcher, ToolDispatcher)
        or (isinstance(tool_dispatcher, ToolRegistry) and len(tool_dispatcher) > 0)
        or (tool_registry is not None and len(tool_registry) > 0)
    )
    if plugin_mode and resolved_mcp_adapters and not using_registry_override:
        for adapter in resolved_mcp_adapters:
            discover = getattr(adapter, "discover", None)
            if callable(discover) and not getattr(adapter, "_discovered", True):
                try:
                    await discover()
                except Exception:
                    for pending in resolved_mcp_adapters:
                        close = getattr(pending, "close", None)
                        if callable(close):
                            result = close()
                            if inspect.isawaitable(result):
                                await result
                    if browser_tool is not None:
                        close = getattr(browser_tool, "close", None)
                        if callable(close):
                            result = close()
                            if inspect.isawaitable(result):
                                await result
                    raise

    if model_registry is None and plugin_mode:
        model_registry = ModelRegistry(
            entry_points_iter=None if discover_plugins else [],
            builtins=[EchoModelProvider()],
        )
    if plugin_mode and tool_loop is None:
        if isinstance(tool_dispatcher, ToolDispatcher):
            dispatcher = tool_dispatcher
            if tool_registry is None:
                tool_registry = dispatcher.registry
        else:
            if tool_registry is None:
                if isinstance(tool_dispatcher, ToolRegistry) and len(tool_dispatcher) > 0:
                    tool_registry = tool_dispatcher
                else:
                    tool_registry = ToolRegistry(
                        entry_points_iter=None if discover_plugins else [],
                        builtins=_builtin_tools(),
                        available_archive_types=available_archive_types,
                    )
            elif len(tool_registry) == 0:
                tool_registry = ToolRegistry(
                    entry_points_iter=None if discover_plugins else [],
                    builtins=_builtin_tools(),
                    available_archive_types=available_archive_types,
                )
            dispatcher = ToolDispatcher(
                tool_registry,
                policy=web_fetch_policy,
                approval_gate=HarnessApprovalGate(approvals, policy),
                audit_sink=audit_sink,
            )
        if model_provider is None:
            if model_registry is not None:
                selected = next(
                    (
                        item.provider
                        for item in model_registry.available
                        if item.provider is not None and item.manifest.provider_id != "echo"
                    ),
                    None,
                )
                if selected is None and model_registry is not None:
                    selected = next(
                        (
                            item.provider
                            for item in model_registry.available
                            if item.provider is not None
                        ),
                        None,
                    )
                model_provider = selected
            if model_provider is None:
                model_provider = EchoModelProvider()
        tool_loop = ToolLoop(
            model_provider,
            dispatcher,
            description_generator=description_generator,
            max_result_tokens=max_result_tokens,
            spill_sink=resolved_spill_sink,
            context_metadata={
                "archive_engine": archive_engine,
                "archive_storage": archive_engine.storage,
            },
        )
    sessions = SessionService(
        session_log,
        roles,
        policy,
        approvals,
        usage,
        context,
        line_state,
        summaries,
        responder or resolver.make_echo_responder(),
        clock=clock,
        tool_loop=tool_loop,
        compactions=compactions,
        dyn_generator=dyn_generator,
        dyn_summary_generator=dyn_summary_generator,
        dyn_generator_timeout_s=dyn_generator_timeout_s,
        dyn_generator_timeout=dyn_generator_timeout,
        dyn_summary_timeout_s=dyn_summary_timeout_s,
        dyn_summary_generator_timeout_s=dyn_summary_generator_timeout_s,
    )
    orchestrator = AgentOrchestrator(
        sessions,
        roles,
        max_agent_depth=max_agent_depth,
    )
    range_summaries = RangeSummaryService(
        session_log,
        roles,
        context,
        line_state,
        summaries,
        responder or resolver.make_echo_responder(),
        clock=clock,
    )
    return AgentRuntime(
        roles=roles,
        policy=policy,
        approvals=approvals,
        usage=usage,
        context=context,
        line_state=line_state,
        sessions=sessions,
        range_summary_service=range_summaries,
        orchestrator=orchestrator,
        model_registry=model_registry,
        tool_registry=tool_registry,
        tool_loop=tool_loop,
        compactions=compactions,
        dyn_generator=sessions.dyn_generator,
    )


def run(argv: list[str] | None = None) -> int:
    """Запустить CLI через композиционный корень."""

    async def factory(
        ledger_root: Path,
        model_root: Path,
        responder: IResponder | None = None,
    ) -> AgentRuntime:
        return await build_runtime(ledger_root, model_root, responder=responder)

    return _cli_main(argv, runtime_factory=factory)


__all__ = ["AgentRuntime", "build_runtime", "run"]
