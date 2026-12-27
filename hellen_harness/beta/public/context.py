"""Сборка prompt и отпечатка контекста для responder'а.

Это первый срез: роль, история и текущий турн в детерминированном тексте.
Полная сборка из ledger (голова/окно/эффекты/пины) — отдельный долг.
"""

from __future__ import annotations

from typing import cast

from hellen_axis.psi.contracts.alpha import CategoricalValue, Entity, MeasurableValue, TextValue

from hellen_harness.psi.contracts.alpha import (
    DYN_APPLICABLE_STATUSES,
    AgentRole,
    ContextMode,
    DynAuthor,
    DynOwner,
    DynTurn,
    Effect,
    Pin,
    Session,
    SessionProfile,
    Summary,
    Turn,
    TurnStatus,
)
from hellen_harness.psi.contracts.iota import line_hash


def _text(entity: Entity, axis: str) -> str:
    values = entity.facets.get(axis, ())
    if not values:
        return ""
    value = values[0]
    return value.value if isinstance(value, TextValue) else ""


def _tools(entity: Entity) -> str:
    values = entity.facets.get("tool", ())
    return ", ".join(value.value for value in values if isinstance(value, CategoricalValue))


def _turn_meta_suffix(turn: Turn) -> str:
    parts: list[str] = []
    if (
        turn.status is not TurnStatus.COMPLETE
        or turn.finish_reason is not None
        or turn.error_code is not None
    ):
        parts.append(f"status={turn.status.value}")
    if turn.finish_reason is not None:
        parts.append(f"finish_reason={turn.finish_reason.value}")
    if turn.error_code is not None:
        parts.append(f"error_code={turn.error_code}")
    return f" [{' '.join(parts)}]" if parts else ""


def _number(entity: Entity, axis: str) -> str:
    values = entity.facets.get(axis, ())
    if not values:
        return ""
    value = values[0]
    return str(int(value.value)) if isinstance(value, MeasurableValue) else ""


def assemble_prompt(
    session: Session,
    role: Entity,
    history: tuple[Turn, ...],
    user_turn: Turn,
    pins: tuple[Pin, ...] = (),
    effects: tuple[Effect, ...] = (),
    dyn: tuple[DynTurn, ...] = (),
    mode: ContextMode = ContextMode.DYNAMIC,
    raw_tail: int = 0,
    summaries: tuple[Summary, ...] = (),
    role_identity: AgentRole | None = None,
    profile: SessionProfile | None = None,
    owner: DynOwner | str | None = None,
    participant_id: str | None = None,
    context_owner: DynOwner | str | None = None,
    include_shared_dyn: bool = False,
) -> str:
    """Детерминированный текст: роль, пины, эффекты, история, запрос.

    Новый путь (`role_identity`/`profile`) не печатает model/provider:
    backend скрыт, агент видит только role и technical profile.
    """
    if context_owner is not None:
        resolved_alias = DynOwner.coerce(context_owner)
        if owner is not None and DynOwner.coerce(owner) != resolved_alias:
            raise ValueError("context owner conflicts with context_owner")
        owner = resolved_alias
    if participant_id is not None:
        if owner is not None and DynOwner.coerce(owner) != DynOwner.SHARED:
            raise ValueError("context owner conflicts with participant_id")
        context_owner_resolved = DynOwner.participant(participant_id)
    else:
        context_owner_resolved = DynOwner.SHARED if owner is None else DynOwner.coerce(owner)
    all_history = tuple(history)
    history = tuple(
        turn for turn in all_history if turn.owner.is_shared or turn.owner == context_owner_resolved
    )
    if role_identity is not None:
        lines = [
            "HELLEN CONTEXT v2",
            f"session: {session.id}",
            f"role: {role_identity.id}",
            f"role_rev: {session.role_rev if session.role_rev is not None else '-'}",
            f"cwd: {session.cwd}",
            f"project: {session.project or '-'}",
            "role_lar:",
            f"protocol: {role_identity.lar.protocol}",
            f"enabled: {str(role_identity.lar.enabled).lower()}",
            "persona:",
            role_identity.persona or "-",
        ]
        if role_identity.instructions:
            lines.extend(("instructions:", role_identity.instructions))
        if profile is not None:
            lines.extend(
                (
                    "profile:",
                    f"tools: {', '.join(profile.tools) or '-'}",
                    f"capabilities: {', '.join(profile.capabilities) or '-'}",
                    "context_limit: "
                    + (str(profile.context_limit) if profile.context_limit is not None else "-"),
                    f"architecture: {profile.architecture or '-'}",
                    f"workspace_scope: {profile.workspace_scope or '-'}",
                    "max_depth: "
                    + (str(profile.max_depth) if profile.max_depth is not None else "-"),
                )
            )
    else:
        lines = [
            "HELLEN CONTEXT v1",
            f"session: {session.id}",
            f"role: {role.address}",
            f"role_rev: {session.role_rev if session.role_rev is not None else '-'}",
            f"cwd: {session.cwd}",
            f"project: {session.project or '-'}",
            f"model: {_text(role, 'model') or '-'}",
            f"tools: {_tools(role) or '-'}",
            f"max_depth: {_number(role, 'max_depth') or '-'}",
            f"context_mode: {mode.value}",
            f"raw_tail: {raw_tail}",
            "persona:",
            _text(role, "persona") or "-",
        ]
    visible_pins = tuple(
        pin for pin in pins if pin.owner.is_shared or pin.owner == context_owner_resolved
    )
    if visible_pins:
        lines.append("pins:")
        lines.extend(f"- {pin.text}" for pin in visible_pins)
    if effects:
        lines.append("effects:")
        for effect in effects:
            suffix = " irreversible" if effect.irreversible else ""
            undo = f" undo={effect.undo_ref}" if effect.undo_ref else ""
            lines.append(f"- {effect.kind.value} {effect.path}{suffix}{undo}")
    lines.append("history:")
    tail_start = 0 if mode is ContextMode.STATIC else max(0, len(history) - raw_tail)
    range_at: dict[int, tuple[Summary, int]] = {}
    summary_at: dict[int, Summary] = {}
    summary_skip: set[int] = set()
    visible_id_to_index = {turn.id: index for index, turn in enumerate(history)}
    full_id_to_index = {turn.id: index for index, turn in enumerate(all_history)}
    covered_by_owner: dict[DynOwner, set[int]] = {}
    summary_candidates: list[tuple[Summary, set[int], int, int]] = []
    for summary in sorted(summaries, key=lambda item: len(item.turns), reverse=True):
        if summary.orphaned:
            continue
        if not (summary.owner.is_shared or summary.owner == context_owner_resolved):
            continue
        indices = [
            visible_id_to_index[turn_id]
            for turn_id in summary.turns
            if turn_id in visible_id_to_index
        ]
        if len(indices) != len(summary.turns):
            continue
        start = min(indices)
        end = max(indices)
        coverage = set(indices)
        if line_hash(history[: end + 1]) != summary.snapshot.line_hash:
            full_indices = [
                full_id_to_index[turn_id]
                for turn_id in summary.turns
                if turn_id in full_id_to_index
            ]
            if len(full_indices) != len(summary.turns):
                continue
            summary_full_end = max(full_indices)
            if line_hash(all_history[: summary_full_end + 1]) != summary.snapshot.line_hash:
                continue
        owner_covered = covered_by_owner.setdefault(summary.owner, set())
        if coverage & owner_covered:
            continue
        owner_covered.update(coverage)
        summary_candidates.append((summary, coverage, start, end))
    conflicting: set[int] = set()
    for left in range(len(summary_candidates)):
        left_summary, left_coverage, _, _ = summary_candidates[left]
        for right in range(left + 1, len(summary_candidates)):
            right_summary, right_coverage, _, _ = summary_candidates[right]
            if left_summary.owner == right_summary.owner:
                continue
            if left_coverage & right_coverage:
                conflicting.add(left)
                conflicting.add(right)
    for candidate_index, (summary, coverage, start, end) in enumerate(summary_candidates):
        if candidate_index in conflicting:
            continue
        if coverage == set(range(start, end + 1)):
            range_at[start] = (summary, end - start + 1)
        else:
            summary_at[start] = summary
            summary_skip.update(coverage)

    # Dyn range projection (ADR-0011): per-turn compatibility + whole-turn ranges.
    dyn_range_at: dict[int, tuple[DynTurn, int]] = {}
    dyn_per_turn_at: dict[int, DynTurn] = {}
    shared_range_at: dict[int, str] = {}
    shared_per_turn_at: dict[int, DynTurn] = {}
    shared_skip: set[int] = set()
    if mode is ContextMode.DYNAMIC and dyn:
        id_to_index = {turn.id: index for index, turn in enumerate(history)}
        full_id_to_index = {turn.id: index for index, turn in enumerate(all_history)}
        owner_dyn = [item for item in dyn if item.owner == context_owner_resolved]
        superseded_ids = {str(item.supersedes) for item in owner_dyn if item.supersedes is not None}
        active_dyn = [
            item
            for item in owner_dyn
            if item.author is DynAuthor.AGENT
            and item.status in DYN_APPLICABLE_STATUSES
            and str(item.id) not in superseded_ids
        ]
        per_turn_candidates: dict[int, DynTurn] = {}
        range_candidates: list[tuple[int, int, DynTurn]] = []
        for item in sorted(active_dyn, key=lambda entry: (entry.created_at, str(entry.id))):
            start_turn = item.start_turn
            end_turn = item.end_turn
            if start_turn == end_turn:
                index = id_to_index.get(item.static_turn_id)
                if index is None:
                    continue
                # Non-complete/interrupted turns are never covered by active dyn.
                if history[index].status is not TurnStatus.COMPLETE:
                    continue
                # Legacy per-turn summaries keep compatibility regardless of covers.
                if index < tail_start:
                    per_turn_candidates[index] = item
                continue
            start_index = id_to_index.get(start_turn)
            end_index = id_to_index.get(end_turn)
            if start_index is None or end_index is None or start_index > end_index:
                continue
            full_start = full_id_to_index.get(start_turn)
            full_end = full_id_to_index.get(end_turn)
            visible_range = item.covers_from == start_index and item.covers_to == end_index
            full_range = (
                full_start is not None
                and full_end is not None
                and full_start <= full_end
                and item.covers_from == full_start
                and item.covers_to == full_end
            )
            if not (visible_range or full_range):
                continue
            if end_index >= tail_start:
                continue
            if any(
                history[pos].status is not TurnStatus.COMPLETE
                for pos in range(start_index, end_index + 1)
            ):
                continue
            range_candidates.append((start_index, end_index, item))
        entries: list[tuple[set[int], str, object]] = []
        for index, item in per_turn_candidates.items():
            entries.append(({index}, "turn", (index, item)))
        for start, end, item in range_candidates:
            entries.append((set(range(start, end + 1)), "range", (start, end, item)))
        invalid: set[int] = set()
        for left in range(len(entries)):
            for right in range(left + 1, len(entries)):
                if entries[left][0] & entries[right][0]:
                    invalid.add(left)
                    invalid.add(right)
        for entry_index, (_coverage, kind, payload) in enumerate(entries):
            if entry_index in invalid:
                continue
            if kind == "turn":
                turn_index, turn_item = cast(tuple[int, DynTurn], payload)
                dyn_per_turn_at[turn_index] = turn_item
            else:
                range_start, range_end, range_item = cast(tuple[int, int, DynTurn], payload)
                dyn_range_at[range_start] = (
                    range_item,
                    range_end - range_start + 1,
                )

    if (
        mode is ContextMode.DYNAMIC
        and dyn
        and include_shared_dyn
        and not context_owner_resolved.is_shared
    ):
        shared_history = tuple(turn for turn in all_history if turn.owner.is_shared)
        shared_id_to_index = {turn.id: index for index, turn in enumerate(shared_history)}
        visible_id_to_index = {turn.id: index for index, turn in enumerate(history)}
        full_id_to_index = {turn.id: index for index, turn in enumerate(all_history)}
        shared_owner_dyn = [item for item in dyn if item.owner.is_shared]
        shared_superseded = {
            str(item.supersedes) for item in shared_owner_dyn if item.supersedes is not None
        }
        shared_active = [
            item
            for item in shared_owner_dyn
            if item.author is DynAuthor.AGENT
            and item.status in DYN_APPLICABLE_STATUSES
            and str(item.id) not in shared_superseded
        ]
        shared_per_turn_candidates: dict[int, DynTurn] = {}
        shared_range_candidates: list[tuple[int, int, DynTurn]] = []
        for item in sorted(shared_active, key=lambda entry: (entry.created_at, str(entry.id))):
            start_turn = item.start_turn
            end_turn = item.end_turn
            if start_turn == end_turn:
                shared_index = shared_id_to_index.get(item.static_turn_id)
                if shared_index is None:
                    continue
                if shared_history[shared_index].status is not TurnStatus.COMPLETE:
                    continue
                visible_index = visible_id_to_index.get(item.static_turn_id)
                if visible_index is None or visible_index >= tail_start:
                    continue
                shared_per_turn_candidates[visible_index] = item
                continue
            shared_start = shared_id_to_index.get(start_turn)
            shared_end = shared_id_to_index.get(end_turn)
            if shared_start is None or shared_end is None or shared_start > shared_end:
                continue
            full_start = full_id_to_index.get(start_turn)
            full_end = full_id_to_index.get(end_turn)
            visible_range = item.covers_from == shared_start and item.covers_to == shared_end
            full_range = (
                full_start is not None
                and full_end is not None
                and full_start <= full_end
                and item.covers_from == full_start
                and item.covers_to == full_end
            )
            if not (visible_range or full_range):
                continue
            covered_visible = [
                index
                for pos in range(shared_start, shared_end + 1)
                for index in [visible_id_to_index.get(shared_history[pos].id)]
                if index is not None
            ]
            if not covered_visible:
                continue
            if max(covered_visible) >= tail_start:
                continue
            if any(
                shared_history[pos].status is not TurnStatus.COMPLETE
                for pos in range(shared_start, shared_end + 1)
            ):
                continue
            shared_range_candidates.append((shared_start, shared_end, item))
        participant_covered: set[int] = set()
        for start_index, (_, length) in dyn_range_at.items():
            participant_covered.update(range(start_index, start_index + length))
        participant_covered.update(dyn_per_turn_at)
        shared_entries: list[tuple[set[int], str, object]] = []
        for visible_index, item in shared_per_turn_candidates.items():
            shared_entries.append(({visible_index}, "turn", (visible_index, item)))
        for shared_start, shared_end, item in shared_range_candidates:
            covered = {
                index
                for pos in range(shared_start, shared_end + 1)
                for index in [visible_id_to_index.get(shared_history[pos].id)]
                if index is not None
            }
            shared_entries.append((covered, "range", (covered, item)))
        shared_invalid: set[int] = set()
        for left in range(len(shared_entries)):
            for right in range(left + 1, len(shared_entries)):
                if shared_entries[left][0] & shared_entries[right][0]:
                    shared_invalid.add(left)
                    shared_invalid.add(right)
        for entry_index, (coverage, kind, payload) in enumerate(shared_entries):
            if entry_index in shared_invalid:
                continue
            if coverage & participant_covered:
                continue
            if kind == "turn":
                turn_index, turn_item = cast(tuple[int, DynTurn], payload)
                shared_per_turn_at[turn_index] = turn_item
                shared_skip.add(turn_index)
            else:
                covered_indices, range_item = cast(tuple[set[int], DynTurn], payload)
                if not covered_indices:
                    continue
                first_index = min(covered_indices)
                if first_index in shared_range_at:
                    continue
                shared_range_at[first_index] = range_item.text
                shared_skip.update(covered_indices)

    index = 0
    while index < len(history):
        if index in range_at:
            summary, length = range_at[index]
            lines.append(f"[range summary]: {summary.text}")
            index += length
            continue
        if index in summary_at:
            lines.append(f"[range summary]: {summary_at[index].text}")
            index += 1
            continue
        if index in summary_skip:
            index += 1
            continue
        if index in dyn_range_at:
            dyn_range_summary, length = dyn_range_at[index]
            lines.append(f"[range summary]: {dyn_range_summary.text}")
            index += length
            continue
        if index in shared_range_at:
            lines.append(f"[range summary]: {shared_range_at[index]}")
            index += 1
            continue
        turn = history[index]
        shared_turn_summary = shared_per_turn_at.get(index)
        if shared_turn_summary is not None:
            lines.append(f"{turn.author.value} [summary]: {shared_turn_summary.text}")
            index += 1
            continue
        dyn_per_turn_summary = dyn_per_turn_at.get(index)
        if dyn_per_turn_summary is not None:
            lines.append(f"{turn.author.value} [summary]: {dyn_per_turn_summary.text}")
        elif index in shared_skip:
            index += 1
            continue
        else:
            lines.append(f"{turn.author.value}: {turn.text}{_turn_meta_suffix(turn)}")
        index += 1
    lines.extend(("current user:", f"{user_turn.text}{_turn_meta_suffix(user_turn)}"))
    return "\n".join(lines)


__all__ = ["assemble_prompt", "assemble_range_prompt"]


def assemble_range_prompt(
    session: Session,
    role: Entity,
    line: tuple[Turn, ...],
    selected: tuple[int, ...],
    *,
    target_chars: int,
    target_tokens: int,
    ratio: float,
    pins: tuple[Pin, ...] = (),
    effects: tuple[Effect, ...] = (),
) -> str:
    """Полный диалог с маркерами выбранного диапазона и целевым размером."""
    if not selected:
        raise ValueError("selected range must be non-empty")
    start = min(selected)
    end = max(selected)
    lines = [
        "HELLEN RANGE SUMMARY v1",
        f"session: {session.id}",
        f"role: {role.address}",
        f"ratio: {ratio}",
        f"target_chars: {target_chars}",
        f"target_tokens: {target_tokens}",
        "persona:",
        _text(role, "persona") or "-",
    ]
    if pins:
        lines.append("pins:")
        lines.extend(f"- {pin.text}" for pin in pins)
    if effects:
        lines.append("effects:")
        for effect in effects:
            lines.append(f"- {effect.kind.value} {effect.path}")
    lines.append("dialog:")
    for index, turn in enumerate(line):
        if index == start:
            lines.append("[[SELECTED START]]")
        lines.append(f"{index}:{turn.author.value}: {turn.text}{_turn_meta_suffix(turn)}")
        if index == end:
            lines.append("[[SELECTED END]]")
    lines.extend(
        (
            "instruction:",
            "Return only a compact summary of the selected messages.",
            f"Do not exceed {target_chars} characters / {target_tokens} tokens.",
            "Preserve decisions, constraints and unresolved questions.",
        )
    )
    return "\n".join(lines)
