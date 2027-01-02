"""Archive type plugin: hellen.session.

Манифест — данные для Agora archive engine. Рантайм ledger не переносится:
здесь описаны namespace, type, object kinds, оси и KindPolicy.
"""

from __future__ import annotations

from hellen_agora.psi.contracts.alpha import (
    ARCHIVE_TYPE_CONTRACT_RANGE,
    ArchiveTypeManifest,
)
from hellen_axis.psi.contracts.alpha import (
    AxisDefinition,
    AxisKind,
    DeleteMode,
    Kind,
    KindPolicy,
    MutationMode,
    OnDelete,
    RefClass,
)

SESSION_OBJECT_KINDS: tuple[str, ...] = (
    "session",
    "participant",
    "agent",
    "exchange",
    "turn",
    "step",
    "pin",
    "note",
    "summary",
    "compaction_checkpoint",
    "model_profile",
    "project_ref",
    "tool_effect",
    "topic",
)

SESSION_ARCHIVE_AXES: tuple[AxisDefinition, ...] = (
    # Session
    AxisDefinition(
        name="session_title",
        kind=AxisKind.TEXT,
        searchable=True,
        sortable=True,
        display_name="Session title",
    ),
    AxisDefinition(name="session_role", kind=AxisKind.TEXT),
    AxisDefinition(name="session_cwd", kind=AxisKind.TEXT),
    AxisDefinition(name="session_project", kind=AxisKind.TEXT),
    AxisDefinition(
        name="session_context_mode",
        kind=AxisKind.CATEGORICAL,
        strict=True,
        values=("dynamic", "static"),
    ),
    AxisDefinition(
        name="session_parent",
        kind=AxisKind.REFERENCE,
        target=Kind("hellen.session.session"),
    ),
    AxisDefinition(
        name="session_model_profile",
        kind=AxisKind.REFERENCE,
        target=Kind("hellen.session.model_profile"),
    ),
    AxisDefinition(name="session_role_rev", kind=AxisKind.MEASURABLE),
    AxisDefinition(name="role_archive_policy", kind=AxisKind.TEXT),
    AxisDefinition(name="role_archive_character_id", kind=AxisKind.TEXT, searchable=True),
    AxisDefinition(name="role_archive_character_ref", kind=AxisKind.TEXT),
    AxisDefinition(
        name="role_archive_allowed_archive_ids",
        kind=AxisKind.TEXT,
        multi=True,
        searchable=True,
    ),
    AxisDefinition(
        name="role_archive_allowed_kinds",
        kind=AxisKind.TEXT,
        multi=True,
        searchable=True,
    ),
    AxisDefinition(
        name="role_archive_read_mode",
        kind=AxisKind.CATEGORICAL,
        strict=True,
        values=("all", "shared_related", "kind_filter"),
    ),
    AxisDefinition(
        name="role_archive_write_mode",
        kind=AxisKind.CATEGORICAL,
        strict=True,
        values=("all", "edit_own", "append_clarification", "approval_only"),
    ),
    AxisDefinition(name="session_budget_turns", kind=AxisKind.MEASURABLE),
    AxisDefinition(name="session_budget_tokens_in", kind=AxisKind.MEASURABLE),
    AxisDefinition(name="session_budget_minutes", kind=AxisKind.MEASURABLE),
    AxisDefinition(name="session_created_at", kind=AxisKind.DATE, sortable=True),
    AxisDefinition(name="session_updated_at", kind=AxisKind.DATE, sortable=True),
    AxisDefinition(name="session_profile", kind=AxisKind.TEXT),
    AxisDefinition(
        name="session_topic",
        kind=AxisKind.REFERENCE,
        target=Kind("hellen.session.topic"),
        ref_class=RefClass.SOFT,
        on_delete=OnDelete.SET_NULL,
    ),
    AxisDefinition(
        name="session_pinned",
        kind=AxisKind.CATEGORICAL,
        strict=True,
        values=("true", "false"),
        searchable=True,
    ),
    AxisDefinition(name="session_pin_order", kind=AxisKind.MEASURABLE, sortable=True),
    # Session topic
    AxisDefinition(
        name="topic_title",
        kind=AxisKind.TEXT,
        searchable=True,
        sortable=True,
        display_name="Topic title",
    ),
    AxisDefinition(name="topic_description", kind=AxisKind.TEXT, searchable=True),
    AxisDefinition(name="topic_icon", kind=AxisKind.TEXT),
    AxisDefinition(name="topic_color", kind=AxisKind.TEXT),
    AxisDefinition(
        name="topic_pinned",
        kind=AxisKind.CATEGORICAL,
        strict=True,
        values=("true", "false"),
        searchable=True,
    ),
    AxisDefinition(name="topic_pin_order", kind=AxisKind.MEASURABLE, sortable=True),
    AxisDefinition(name="topic_order", kind=AxisKind.MEASURABLE, sortable=True),
    AxisDefinition(name="topic_created_at", kind=AxisKind.DATE, sortable=True),
    AxisDefinition(name="topic_updated_at", kind=AxisKind.DATE, sortable=True),
    # Participant session member
    AxisDefinition(name="participant_id", kind=AxisKind.TEXT, searchable=True),
    AxisDefinition(
        name="participant_session",
        kind=AxisKind.REFERENCE,
        target=Kind("hellen.session.session"),
    ),
    AxisDefinition(
        name="participant_kind",
        kind=AxisKind.CATEGORICAL,
        strict=True,
        values=("user", "agent"),
    ),
    AxisDefinition(name="participant_role_id", kind=AxisKind.TEXT),
    AxisDefinition(name="participant_profile_key", kind=AxisKind.TEXT),
    AxisDefinition(name="participant_display_name", kind=AxisKind.TEXT, searchable=True),
    AxisDefinition(
        name="participant_status",
        kind=AxisKind.CATEGORICAL,
        strict=True,
        values=("active", "disabled"),
    ),
    AxisDefinition(name="participant_metadata", kind=AxisKind.TEXT),
    AxisDefinition(name="participant_order", kind=AxisKind.MEASURABLE, sortable=True),
    AxisDefinition(name="participant_created_at", kind=AxisKind.DATE, sortable=True),
    AxisDefinition(name="participant_updated_at", kind=AxisKind.DATE, sortable=True),
    # Agent checkpoint (long-lived/checkpoint metadata)
    AxisDefinition(name="agent_id", kind=AxisKind.TEXT, searchable=True, sortable=True),
    AxisDefinition(
        name="agent_session",
        kind=AxisKind.REFERENCE,
        target=Kind("hellen.session.session"),
    ),
    AxisDefinition(
        name="agent_parent",
        kind=AxisKind.REFERENCE,
        target=Kind("hellen.session.session"),
    ),
    AxisDefinition(name="agent_role", kind=AxisKind.TEXT),
    AxisDefinition(
        name="agent_mode",
        kind=AxisKind.CATEGORICAL,
        strict=True,
        values=("subagent", "long_lived", "reviewer"),
    ),
    AxisDefinition(name="agent_profile", kind=AxisKind.TEXT),
    AxisDefinition(name="agent_project", kind=AxisKind.TEXT),
    AxisDefinition(name="agent_cwd", kind=AxisKind.TEXT),
    AxisDefinition(
        name="agent_status",
        kind=AxisKind.CATEGORICAL,
        strict=True,
        values=("starting", "running", "waiting", "done", "failed", "stopped"),
    ),
    AxisDefinition(name="agent_result", kind=AxisKind.TEXT),
    AxisDefinition(name="agent_report", kind=AxisKind.TEXT),
    AxisDefinition(name="agent_inbox", kind=AxisKind.TEXT),
    AxisDefinition(name="agent_timeout_sec", kind=AxisKind.MEASURABLE),
    AxisDefinition(name="agent_created_at", kind=AxisKind.DATE, sortable=True),
    AxisDefinition(name="agent_updated_at", kind=AxisKind.DATE, sortable=True),
    # Exchange
    AxisDefinition(
        name="exchange_session",
        kind=AxisKind.REFERENCE,
        target=Kind("hellen.session.session"),
    ),
    AxisDefinition(
        name="exchange_parent",
        kind=AxisKind.REFERENCE,
        target=Kind("hellen.session.exchange"),
    ),
    AxisDefinition(name="exchange_branch", kind=AxisKind.TEXT),
    AxisDefinition(name="exchange_created_at", kind=AxisKind.DATE, sortable=True),
    # Turn
    AxisDefinition(
        name="turn_session",
        kind=AxisKind.REFERENCE,
        target=Kind("hellen.session.session"),
    ),
    AxisDefinition(
        name="turn_exchange",
        kind=AxisKind.REFERENCE,
        target=Kind("hellen.session.exchange"),
    ),
    AxisDefinition(
        name="turn_parent",
        kind=AxisKind.REFERENCE,
        target=Kind("hellen.session.turn"),
    ),
    AxisDefinition(
        name="turn_author",
        kind=AxisKind.CATEGORICAL,
        strict=True,
        values=("user", "agent", "tool"),
        searchable=True,
    ),
    AxisDefinition(name="turn_text", kind=AxisKind.TEXT, searchable=True),
    AxisDefinition(name="turn_seq", kind=AxisKind.MEASURABLE, sortable=True),
    AxisDefinition(name="turn_branch", kind=AxisKind.TEXT),
    AxisDefinition(name="turn_frame_id", kind=AxisKind.TEXT),
    AxisDefinition(name="turn_created_at", kind=AxisKind.DATE, sortable=True),
    AxisDefinition(name="turn_attachments", kind=AxisKind.TEXT),
    AxisDefinition(
        name="turn_status",
        kind=AxisKind.CATEGORICAL,
        strict=True,
        values=("complete", "partial", "interrupted", "failed"),
    ),
    AxisDefinition(
        name="turn_finish_reason",
        kind=AxisKind.CATEGORICAL,
        strict=True,
        values=("stop", "max_output", "interrupted", "error", "budget_exhausted"),
    ),
    AxisDefinition(name="turn_error_code", kind=AxisKind.TEXT),
    AxisDefinition(
        name="turn_kind",
        kind=AxisKind.CATEGORICAL,
        strict=True,
        values=("user_message", "agent_run"),
    ),
    AxisDefinition(name="turn_owner", kind=AxisKind.TEXT, searchable=True),
    AxisDefinition(name="turn_sender_participant_id", kind=AxisKind.TEXT),
    AxisDefinition(name="turn_target_participant_id", kind=AxisKind.TEXT),
    # Step
    AxisDefinition(
        name="step_session",
        kind=AxisKind.REFERENCE,
        target=Kind("hellen.session.session"),
    ),
    AxisDefinition(
        name="step_exchange",
        kind=AxisKind.REFERENCE,
        target=Kind("hellen.session.exchange"),
    ),
    AxisDefinition(
        name="step_turn",
        kind=AxisKind.REFERENCE,
        target=Kind("hellen.session.turn"),
    ),
    AxisDefinition(name="step_index", kind=AxisKind.MEASURABLE, sortable=True),
    AxisDefinition(name="step_iteration", kind=AxisKind.MEASURABLE),
    AxisDefinition(name="step_call_id", kind=AxisKind.TEXT),
    AxisDefinition(name="step_result_call_id", kind=AxisKind.TEXT),
    AxisDefinition(name="step_result_name", kind=AxisKind.TEXT),
    AxisDefinition(
        name="step_ok",
        kind=AxisKind.CATEGORICAL,
        strict=True,
        values=("true", "false"),
    ),
    AxisDefinition(name="step_error", kind=AxisKind.TEXT),
    AxisDefinition(
        name="step_status",
        kind=AxisKind.CATEGORICAL,
        strict=True,
        values=("ok", "partial", "unknown"),
    ),
    AxisDefinition(name="step_error_code", kind=AxisKind.TEXT),
    AxisDefinition(name="step_model_text", kind=AxisKind.TEXT),
    AxisDefinition(name="step_description", kind=AxisKind.TEXT),
    AxisDefinition(
        name="step_description_source",
        kind=AxisKind.CATEGORICAL,
        strict=True,
        values=("agent", "tool", "generator", "none"),
    ),
    AxisDefinition(
        name="step_kind",
        kind=AxisKind.CATEGORICAL,
        strict=True,
        values=(
            "assistant",
            "tool_call",
            "tool_result",
            "approval",
            "subagent",
            "user_input",
        ),
    ),
    AxisDefinition(
        name="step_actor",
        kind=AxisKind.CATEGORICAL,
        strict=True,
        values=("user", "agent", "tool"),
    ),
    AxisDefinition(name="step_message_id", kind=AxisKind.TEXT),
    AxisDefinition(name="step_inbox_id", kind=AxisKind.TEXT),
    AxisDefinition(
        name="step_input_status",
        kind=AxisKind.CATEGORICAL,
        strict=True,
        values=("delivered", "cancelled"),
    ),
    AxisDefinition(name="step_input_format", kind=AxisKind.TEXT),
    AxisDefinition(name="step_attachments", kind=AxisKind.TEXT),
    AxisDefinition(name="step_tool", kind=AxisKind.TEXT),
    AxisDefinition(name="step_input", kind=AxisKind.TEXT),
    AxisDefinition(name="step_output", kind=AxisKind.TEXT),
    AxisDefinition(name="step_created_at", kind=AxisKind.DATE, sortable=True),
    # Pin
    AxisDefinition(
        name="pin_session",
        kind=AxisKind.REFERENCE,
        target=Kind("hellen.session.session"),
    ),
    AxisDefinition(
        name="pin_target",
        kind=AxisKind.REFERENCE,
        target=Kind("hellen.session.turn"),
    ),
    AxisDefinition(name="pin_text", kind=AxisKind.TEXT, searchable=True),
    AxisDefinition(name="pin_owner", kind=AxisKind.TEXT, searchable=True),
    AxisDefinition(
        name="pin_author",
        kind=AxisKind.CATEGORICAL,
        strict=True,
        values=("user", "agent"),
    ),
    AxisDefinition(
        name="pin_supersedes",
        kind=AxisKind.REFERENCE,
        target=Kind("hellen.session.pin"),
    ),
    AxisDefinition(name="pin_priority", kind=AxisKind.MEASURABLE, sortable=True),
    AxisDefinition(name="pin_order", kind=AxisKind.MEASURABLE, sortable=True),
    AxisDefinition(name="pin_created_at", kind=AxisKind.DATE, sortable=True),
    AxisDefinition(name="pin_updated_at", kind=AxisKind.DATE, sortable=True),
    # Note
    AxisDefinition(
        name="note_session",
        kind=AxisKind.REFERENCE,
        target=Kind("hellen.session.session"),
    ),
    AxisDefinition(
        name="note_author",
        kind=AxisKind.CATEGORICAL,
        strict=True,
        values=("agent", "user"),
    ),
    AxisDefinition(name="note_owner", kind=AxisKind.TEXT, searchable=True),
    AxisDefinition(name="note_text", kind=AxisKind.TEXT, searchable=True),
    AxisDefinition(
        name="note_supersedes",
        kind=AxisKind.REFERENCE,
        target=Kind("hellen.session.note"),
    ),
    AxisDefinition(name="note_order", kind=AxisKind.MEASURABLE, sortable=True),
    AxisDefinition(name="note_created_at", kind=AxisKind.DATE, sortable=True),
    AxisDefinition(name="note_updated_at", kind=AxisKind.DATE, sortable=True),
    # Summary
    AxisDefinition(
        name="summary_session",
        kind=AxisKind.REFERENCE,
        target=Kind("hellen.session.session"),
    ),
    AxisDefinition(
        name="summary_kind",
        kind=AxisKind.CATEGORICAL,
        strict=True,
        values=("manual", "compaction", "dyn"),
    ),
    AxisDefinition(
        name="summary_author",
        kind=AxisKind.CATEGORICAL,
        strict=True,
        values=("agent", "fallback"),
    ),
    AxisDefinition(name="summary_owner", kind=AxisKind.TEXT, searchable=True),
    AxisDefinition(name="summary_covers_from", kind=AxisKind.MEASURABLE),
    AxisDefinition(name="summary_covers_to", kind=AxisKind.MEASURABLE),
    AxisDefinition(
        name="summary_start_turn",
        kind=AxisKind.REFERENCE,
        target=Kind("hellen.session.turn"),
    ),
    AxisDefinition(
        name="summary_end_turn",
        kind=AxisKind.REFERENCE,
        target=Kind("hellen.session.turn"),
    ),
    AxisDefinition(
        name="summary_status",
        kind=AxisKind.CATEGORICAL,
        strict=True,
        values=(
            "active",
            "complete",
            "ok",
            "partial",
            "stale",
            "superseded",
            "unknown",
        ),
    ),
    AxisDefinition(
        name="summary_dyn_parent",
        kind=AxisKind.REFERENCE,
        target=Kind("hellen.session.summary"),
    ),
    AxisDefinition(
        name="summary_covers",
        kind=AxisKind.REFERENCE,
        multi=True,
        target=Kind("hellen.session.turn"),
    ),
    AxisDefinition(name="summary_source", kind=AxisKind.TEXT, searchable=True),
    AxisDefinition(name="summary_usage_prompt_tokens", kind=AxisKind.MEASURABLE),
    AxisDefinition(name="summary_usage_completion_tokens", kind=AxisKind.MEASURABLE),
    AxisDefinition(name="summary_usage_total_tokens", kind=AxisKind.MEASURABLE),
    AxisDefinition(name="summary_text", kind=AxisKind.TEXT, searchable=True),
    AxisDefinition(
        name="summary_supersedes",
        kind=AxisKind.REFERENCE,
        target=Kind("hellen.session.summary"),
    ),
    AxisDefinition(name="summary_created_at", kind=AxisKind.DATE, sortable=True),
    # CompactionCheckpoint
    AxisDefinition(
        name="compaction_session",
        kind=AxisKind.REFERENCE,
        target=Kind("hellen.session.session"),
    ),
    AxisDefinition(
        name="compaction_tip",
        kind=AxisKind.REFERENCE,
        target=Kind("hellen.session.turn"),
    ),
    AxisDefinition(name="compaction_line_hash", kind=AxisKind.TEXT),
    AxisDefinition(
        name="compaction_context_mode",
        kind=AxisKind.CATEGORICAL,
        strict=True,
        values=("dynamic", "static"),
    ),
    AxisDefinition(name="compaction_source_hash", kind=AxisKind.TEXT),
    AxisDefinition(
        name="compaction_status",
        kind=AxisKind.CATEGORICAL,
        strict=True,
        values=("active", "sealed", "superseded", "stale", "unknown"),
    ),
    AxisDefinition(
        name="compaction_supersedes",
        kind=AxisKind.REFERENCE,
        target=Kind("hellen.session.compaction_checkpoint"),
    ),
    AxisDefinition(
        name="compaction_sealed",
        kind=AxisKind.CATEGORICAL,
        strict=True,
        values=("true", "false"),
    ),
    AxisDefinition(
        name="compaction_covers",
        kind=AxisKind.REFERENCE,
        multi=True,
        target=Kind("hellen.session.turn"),
    ),
    AxisDefinition(name="compaction_owner", kind=AxisKind.TEXT, searchable=True),
    AxisDefinition(name="compaction_text", kind=AxisKind.TEXT, searchable=True),
    AxisDefinition(name="compaction_token_count", kind=AxisKind.MEASURABLE),
    AxisDefinition(
        name="compaction_previous",
        kind=AxisKind.REFERENCE,
        target=Kind("hellen.session.compaction_checkpoint"),
    ),
    AxisDefinition(
        name="compaction_orphaned",
        kind=AxisKind.CATEGORICAL,
        strict=True,
        values=("true", "false"),
    ),
    AxisDefinition(name="compaction_created_at", kind=AxisKind.DATE, sortable=True),
    # ModelProfile (provider/model remain archive metadata; prompt hides them)
    AxisDefinition(name="model_profile_provider", kind=AxisKind.TEXT),
    AxisDefinition(name="model_profile_model", kind=AxisKind.TEXT),
    AxisDefinition(name="model_profile_label", kind=AxisKind.TEXT),
    AxisDefinition(name="model_profile_context_window", kind=AxisKind.MEASURABLE),
    AxisDefinition(name="model_profile_max_output", kind=AxisKind.MEASURABLE),
    AxisDefinition(name="model_profile_params", kind=AxisKind.TEXT),
    AxisDefinition(name="model_profile_credential_ref", kind=AxisKind.TEXT),
    AxisDefinition(
        name="model_profile_capabilities",
        kind=AxisKind.CATEGORICAL,
        multi=True,
    ),
    AxisDefinition(name="model_profile_created_at", kind=AxisKind.DATE, sortable=True),
    AxisDefinition(name="model_profile_updated_at", kind=AxisKind.DATE, sortable=True),
    # ProjectRef
    AxisDefinition(name="project_ref_name", kind=AxisKind.TEXT, searchable=True),
    AxisDefinition(name="project_ref_title", kind=AxisKind.TEXT),
    AxisDefinition(name="project_ref_path", kind=AxisKind.TEXT),
    AxisDefinition(name="project_ref_workspace_scope", kind=AxisKind.TEXT),
    AxisDefinition(name="project_ref_created_at", kind=AxisKind.DATE, sortable=True),
    # ToolEffect
    AxisDefinition(
        name="tool_effect_session",
        kind=AxisKind.REFERENCE,
        target=Kind("hellen.session.session"),
    ),
    AxisDefinition(
        name="tool_effect_step",
        kind=AxisKind.REFERENCE,
        target=Kind("hellen.session.step"),
    ),
    AxisDefinition(name="tool_effect_tool_id", kind=AxisKind.TEXT),
    AxisDefinition(
        name="tool_effect_kind",
        kind=AxisKind.CATEGORICAL,
        strict=True,
        values=("fs_write", "fs_delete", "fs_move", "network", "process", "external"),
    ),
    AxisDefinition(name="tool_effect_target", kind=AxisKind.TEXT),
    AxisDefinition(name="tool_effect_before_hash", kind=AxisKind.TEXT),
    AxisDefinition(name="tool_effect_after_hash", kind=AxisKind.TEXT),
    AxisDefinition(name="tool_effect_summary", kind=AxisKind.TEXT, searchable=True),
    AxisDefinition(name="tool_effect_idempotency_key", kind=AxisKind.TEXT),
    AxisDefinition(
        name="tool_effect_status",
        kind=AxisKind.CATEGORICAL,
        strict=True,
        values=("applied", "failed", "partial"),
    ),
    AxisDefinition(
        name="tool_effect_actor",
        kind=AxisKind.CATEGORICAL,
        strict=True,
        values=("agent", "tool"),
    ),
    AxisDefinition(
        name="tool_effect_context_policy",
        kind=AxisKind.CATEGORICAL,
        strict=True,
        values=("always", "summary", "never"),
    ),
    AxisDefinition(name="tool_effect_created_at", kind=AxisKind.DATE, sortable=True),
)

SESSION_KIND_POLICIES: tuple[KindPolicy, ...] = (
    KindPolicy(kind=Kind("session"), mutation=MutationMode.MUTABLE, delete=DeleteMode.TOMBSTONE),
    KindPolicy(kind=Kind("topic"), mutation=MutationMode.MUTABLE, delete=DeleteMode.TOMBSTONE),
    KindPolicy(
        kind=Kind("participant"),
        mutation=MutationMode.MUTABLE,
        delete=DeleteMode.TOMBSTONE,
    ),
    KindPolicy(kind=Kind("agent"), mutation=MutationMode.MUTABLE, delete=DeleteMode.TOMBSTONE),
    KindPolicy(
        kind=Kind("exchange"),
        mutation=MutationMode.APPEND_ONLY,
        delete=DeleteMode.FORBID,
    ),
    KindPolicy(kind=Kind("turn"), mutation=MutationMode.APPEND_ONLY, delete=DeleteMode.FORBID),
    KindPolicy(kind=Kind("step"), mutation=MutationMode.APPEND_ONLY, delete=DeleteMode.FORBID),
    KindPolicy(kind=Kind("pin"), mutation=MutationMode.MUTABLE, delete=DeleteMode.TOMBSTONE),
    KindPolicy(kind=Kind("note"), mutation=MutationMode.MUTABLE, delete=DeleteMode.TOMBSTONE),
    KindPolicy(
        kind=Kind("summary"),
        mutation=MutationMode.IMMUTABLE,
        delete=DeleteMode.FORBID,
    ),
    KindPolicy(
        kind=Kind("compaction_checkpoint"),
        mutation=MutationMode.IMMUTABLE,
        delete=DeleteMode.FORBID,
    ),
    KindPolicy(
        kind=Kind("model_profile"),
        mutation=MutationMode.MUTABLE,
        delete=DeleteMode.TOMBSTONE,
    ),
    KindPolicy(
        kind=Kind("project_ref"),
        mutation=MutationMode.MUTABLE,
        delete=DeleteMode.TOMBSTONE,
    ),
    KindPolicy(
        kind=Kind("tool_effect"),
        mutation=MutationMode.APPEND_ONLY,
        delete=DeleteMode.FORBID,
    ),
)

SESSION_ARCHIVE_TYPE = ArchiveTypeManifest(
    namespace="hellen",
    type_id="session",
    version="1",
    requires_contract=ARCHIVE_TYPE_CONTRACT_RANGE,
    object_kinds=SESSION_OBJECT_KINDS,
    axes=SESSION_ARCHIVE_AXES,
    kind_policies=SESSION_KIND_POLICIES,
    description=(
        "Hellen session archive: sessions, exchanges, memory, model profiles and tool effects."
    ),
    first_party=True,
)

# Compatibility symbol aliases: canonical type_id is now ``session``.
AGENT_OBJECT_KINDS = SESSION_OBJECT_KINDS
AGENT_ARCHIVE_AXES = SESSION_ARCHIVE_AXES
AGENT_KIND_POLICIES = SESSION_KIND_POLICIES
AGENT_ARCHIVE_TYPE = SESSION_ARCHIVE_TYPE


def manifest() -> ArchiveTypeManifest:
    """Entry point factory: Agora registry calls it on discovery."""
    return SESSION_ARCHIVE_TYPE


session_archive_manifest = manifest
agent_archive_manifest = manifest


__all__ = [
    "AGENT_ARCHIVE_AXES",
    "AGENT_ARCHIVE_TYPE",
    "AGENT_KIND_POLICIES",
    "AGENT_OBJECT_KINDS",
    "SESSION_ARCHIVE_AXES",
    "SESSION_ARCHIVE_TYPE",
    "SESSION_KIND_POLICIES",
    "SESSION_OBJECT_KINDS",
    "agent_archive_manifest",
    "manifest",
    "session_archive_manifest",
]
