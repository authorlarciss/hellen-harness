"""Сборка prompt и отпечатка контекста для responder'а.

Это первый срез: роль, история и текущий турн в детерминированном тексте.
Полная сборка из ledger (голова/окно/эффекты/пины) — отдельный долг.
"""

from __future__ import annotations

from hellen_axis.psi.contracts.alpha import CategoricalValue, Entity, MeasurableValue, TextValue

from hellen_harness.psi.contracts.alpha import (
    AgentRole,
    ContextMode,
    DynAuthor,
    DynTurn,
    Effect,
    Pin,
    Session,
    SessionProfile,
    Summary,
    Turn,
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
) -> str:
    """Детерминированный текст: роль, пины, эффекты, история, запрос.

    Новый путь (`role_identity`/`profile`) не печатает model/provider:
    backend скрыт, агент видит только role и technical profile.
    """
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
    if pins:
        lines.append("pins:")
        lines.extend(f"- {pin.text}" for pin in pins)
    if effects:
        lines.append("effects:")
        for effect in effects:
            suffix = " irreversible" if effect.irreversible else ""
            undo = f" undo={effect.undo_ref}" if effect.undo_ref else ""
            lines.append(f"- {effect.kind.value} {effect.path}{suffix}{undo}")
    dyn_by_turn = {
        summary.static_turn_id: summary for summary in dyn if summary.author is DynAuthor.AGENT
    }
    lines.append("history:")
    tail_start = 0 if mode is ContextMode.STATIC else max(0, len(history) - raw_tail)
    range_at: dict[int, tuple[Summary, int]] = {}
    covered: set[int] = set()
    for summary in sorted(summaries, key=lambda item: len(item.turns), reverse=True):
        if summary.orphaned:
            continue
        indices = [history.index(turn) for turn in history if turn.id in summary.turns]
        if len(indices) != len(summary.turns):
            continue
        start = min(indices)
        end = max(indices)
        if indices != list(range(start, end + 1)):
            continue
        if line_hash(history[: end + 1]) != summary.snapshot.line_hash:
            continue
        if any(index in covered for index in range(start, end + 1)):
            continue
        range_at[start] = (summary, end - start + 1)
        covered.update(range(start, end + 1))

    index = 0
    while index < len(history):
        if index in range_at:
            summary, length = range_at[index]
            lines.append(f"[range summary]: {summary.text}")
            index += length
            continue
        turn = history[index]
        dyn_summary = dyn_by_turn.get(turn.id) if index < tail_start else None
        if dyn_summary is not None:
            lines.append(f"{turn.author.value} [summary]: {dyn_summary.text}")
        else:
            lines.append(f"{turn.author.value}: {turn.text}")
        index += 1
    lines.extend(("current user:", user_turn.text))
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
        lines.append(f"{index}:{turn.author.value}: {turn.text}")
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
