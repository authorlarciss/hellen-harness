"""HTTP-контракт рантайма для AgentPanel: сессии, турны, сообщения, роли."""

from __future__ import annotations

from collections.abc import AsyncIterator
from dataclasses import dataclass
from typing import Any

from hellen_alphabet.psi.contracts.alpha import Actor
from hellen_axis.psi.contracts.alpha import Entity
from hellen_storage.psi.contracts.alpha import BlobRef
from hellen_storage.psi.contracts.iota import facet_to_data

from hellen_harness.psi.contracts.alpha import (
    AgentError,
    Approval,
    ApprovalRequiredError,
    Budget,
    BudgetExceededError,
    ContextMode,
    ContextSettings,
    DynTurn,
    PolicyDeniedError,
    RoleNotFoundError,
    Session,
    SessionId,
    SessionNotFoundError,
    StreamKind,
    Summary,
    TokenUsage,
    Turn,
    TurnId,
    blocks_from_data,
)
from hellen_harness.psi.contracts.delta import IAgentRuntime

API_VERSION = "1"
API_HEADER = "X-Agent-Api"
BASE = "/api/v1/agent"

#: ApprovalRequiredError возвращает 409: UI показывает approval и повторяет send.
APPROVAL_REQUIRED_STATUS = 409

ENDPOINTS = (
    f"{BASE}/health",
    f"{BASE}/sessions",
    f"{BASE}/sessions/{{id}}/turns",
    f"{BASE}/sessions/{{id}}/messages",
    f"{BASE}/sessions/{{id}}/messages/stream",
    f"{BASE}/sessions/{{id}}/summaries",
    f"{BASE}/sessions/{{id}}/context",
    f"{BASE}/sessions/{{id}}/line",
    f"{BASE}/sessions/{{id}}/turns/{{turn}}/edit",
    f"{BASE}/sessions/{{id}}/turns/{{turn}}/regenerate",
    f"{BASE}/sessions/{{id}}/range-summaries",
    f"{BASE}/sessions/{{id}}/turns/{{turn}}/summary",
    f"{BASE}/roles",
    f"{BASE}/approvals",
    f"{BASE}/approvals/{{id}}/approve",
    f"{BASE}/approvals/{{id}}/deny",
)


@dataclass(frozen=True, slots=True)
class Response:
    """Ответ API: статус и JSON-тело."""

    status: int
    body: dict[str, Any]


def _error(status: int, code: str, message: str) -> Response:
    return Response(status=status, body={"error": {"code": code, "message": message}})


def _range_data(summary: Summary) -> dict[str, Any]:
    return {
        "id": str(summary.id),
        "text": summary.text,
        "turns": [str(turn) for turn in summary.turns],
        "line_hash": summary.snapshot.line_hash,
        "tip": None if summary.snapshot.tip is None else str(summary.snapshot.tip),
        "context_mode": summary.snapshot.context_mode.value,
        "frame_id": summary.snapshot.frame_id,
        "ratio": summary.ratio,
        "orphaned": summary.orphaned,
        "created_at": summary.created_at.isoformat(),
    }


def _context_data(settings: ContextSettings) -> dict[str, Any]:
    return {"mode": settings.mode.value, "raw_tail": settings.raw_tail}


def _dyn_data(dyn: DynTurn) -> dict[str, Any]:
    return {
        "id": str(dyn.id),
        "session_id": str(dyn.session_id),
        "static_turn_id": str(dyn.static_turn_id),
        "covers_from": dyn.covers_from,
        "covers_to": dyn.covers_to,
        "text": dyn.text,
        "author": dyn.author.value,
        "created_at": dyn.created_at.isoformat(),
        "supersedes": None if dyn.supersedes is None else str(dyn.supersedes),
    }


def _session_data(session: Session) -> dict[str, Any]:
    return {
        "id": str(session.id),
        "role": session.role,
        "role_rev": session.role_rev,
        "cwd": session.cwd,
        "project": session.project,
        "context_mode": str(session.context_mode),
        "parent_session": None if session.parent_session is None else str(session.parent_session),
        "budget": None
        if session.budget is None
        else {
            "turns": session.budget.turns,
            "tokens_in": session.budget.tokens_in,
            "minutes": session.budget.minutes,
        },
        "created_at": session.created_at.isoformat(),
    }


def _usage_data(usage: TokenUsage | None) -> dict[str, int] | None:
    if usage is None:
        return None
    return {
        "prompt_tokens": usage.prompt_tokens,
        "completion_tokens": usage.completion_tokens,
        "total_tokens": usage.total_tokens,
    }


def _blob_ref_data(ref: BlobRef) -> dict[str, Any]:
    return {
        "sha256": ref.sha256,
        "media_type": ref.media_type,
        "size": ref.size,
        "uri": f"blob://{ref.sha256}",
    }


def _step_data(step: Any) -> dict[str, Any]:
    kind = getattr(getattr(step, "kind", None), "value", "tool_call")
    if kind == "user_input":
        return {
            "kind": "user_input",
            "iteration": step.iteration,
            "status": step.status.value,
            "message_id": step.message_id,
            "inbox_id": step.inbox_id,
            "text": step.text,
            "attachments": [_blob_ref_data(ref) for ref in step.attachments],
            "input": step.input,
            "actor": step.actor.value,
        }
    return {
        "kind": kind,
        "iteration": step.iteration,
        "status": step.tool_result.status.value,
        "error_code": step.tool_result.error_code,
        "tool_call": _tool_call_data(step.tool_call),
        "tool_result": _tool_result_data(step.tool_result),
        "model_text": step.model_text,
        "description": step.description,
        "description_source": step.description_source.value,
    }


def _turn_data(turn: Turn, *, steps: tuple[Any, ...] = ()) -> dict[str, Any]:
    return {
        "id": str(turn.id),
        "session_id": str(turn.session_id),
        "author": str(turn.author),
        "text": turn.text,
        "parent_id": None if turn.parent_id is None else str(turn.parent_id),
        "branch": turn.branch,
        "frame_id": turn.frame_id,
        "attachments": [_blob_ref_data(ref) for ref in turn.attachments],
        "steps": [_step_data(step) for step in steps],
        "created_at": turn.created_at.isoformat(),
    }


def _parse_attachments(raw: object) -> tuple[BlobRef, ...]:
    if raw is None:
        return ()
    if not isinstance(raw, list):
        raise ValueError("attachments must be a list")
    refs: list[BlobRef] = []
    for item in raw:
        if not isinstance(item, dict):
            raise ValueError("attachment must be an object")
        nested = item.get("blob_ref")
        data = nested if isinstance(nested, dict) else item
        sha256 = data.get("sha256")
        media_type = data.get("media_type")
        size = data.get("size")
        if not isinstance(sha256, str) or not isinstance(media_type, str):
            raise ValueError("attachment sha256/media_type must be strings")
        if isinstance(size, bool) or not isinstance(size, int):
            raise ValueError("attachment size must be an integer")
        refs.append(BlobRef(sha256=sha256, media_type=media_type, size=size))
    return tuple(refs)


def _parse_blocks(raw: object) -> tuple[Any, ...]:
    if raw is None:
        return ()
    if not isinstance(raw, list):
        raise ValueError("blocks must be a list")
    return tuple(blocks_from_data(raw))


def _tool_call_data(call: Any) -> dict[str, Any]:
    return {
        "id": call.id,
        "name": call.name,
        "arguments": call.arguments,
        "description": call.description,
    }


def _tool_result_data(result: Any) -> dict[str, Any]:
    return {
        "call_id": result.call_id,
        "name": result.name,
        "ok": result.ok,
        "output": result.output,
        "error": result.error,
        "status": result.status.value,
        "error_code": result.error_code,
    }


def _approval_data(approval: Approval) -> dict[str, Any]:
    return {
        "id": approval.id,
        "role": approval.role,
        "actor": approval.actor.value,
        "cwd": approval.cwd,
        "project": approval.project,
        "context_mode": approval.context_mode.value,
        "status": approval.status.value,
        "requested_at": approval.requested_at.isoformat(),
        "decided_at": None if approval.decided_at is None else approval.decided_at.isoformat(),
        "decided_by": approval.decided_by,
        "reason": approval.reason,
        "tool_name": approval.tool_name,
        "tool_call_id": approval.tool_call_id,
        "input_hash": approval.input_hash,
    }


def _role_data(role: Entity) -> dict[str, Any]:
    return {
        "id": str(role.id),
        "address": str(role.address),
        "rev": role.rev,
        "facets": {
            axis: [facet_to_data(value) for value in values] for axis, values in role.facets.items()
        },
    }


@dataclass(frozen=True, slots=True)
class AgentApi:
    """Маршруты поверх `IAgentRuntime`; домен не знает HTTP."""

    runtime: IAgentRuntime

    async def handle(
        self,
        method: str,
        path: str,
        query: str,
        body: dict[str, Any] | None = None,
    ) -> Response:
        del query
        try:
            return await self._route(method, path, body)
        except SessionNotFoundError as error:
            return _error(404, "session_not_found", str(error))
        except RoleNotFoundError as error:
            return _error(404, "role_not_found", str(error))
        except PolicyDeniedError as error:
            return _error(403, "policy_denied", str(error))
        except ApprovalRequiredError as error:
            return Response(
                status=APPROVAL_REQUIRED_STATUS,
                body={
                    "error": {
                        "code": "approval_required",
                        "message": str(error),
                        "approval_id": error.approval_id,
                        "status": "approval_required",
                    },
                    "approval_id": error.approval_id,
                    "status": "approval_required",
                },
            )
        except BudgetExceededError as error:
            return _error(409, "budget_exceeded", str(error))
        except KeyError as error:
            return _error(404, "not_found", str(error))
        except ValueError as error:
            return _error(400, "bad_request", str(error))

    async def _route(
        self,
        method: str,
        path: str,
        body: dict[str, Any] | None,
    ) -> Response:
        if method == "GET" and path == f"{BASE}/health":
            return Response(200, {"status": "ok", "agent": API_VERSION})
        if method == "GET" and path == f"{BASE}/sessions":
            sessions = await self.runtime.list_sessions()
            return Response(200, {"sessions": [_session_data(session) for session in sessions]})
        if method == "POST" and path == f"{BASE}/sessions":
            return await self._create_session(body)
        if method == "GET" and path == f"{BASE}/roles":
            roles = await self.runtime.list_roles()
            return Response(200, {"roles": [_role_data(role) for role in roles]})
        if method == "GET" and path == f"{BASE}/approvals":
            approvals = await self.runtime.list_approvals()
            return Response(
                200, {"approvals": [_approval_data(approval) for approval in approvals]}
            )
        approval_prefix = f"{BASE}/approvals/"
        if method == "POST" and path.startswith(approval_prefix):
            rest = path[len(approval_prefix) :]
            approval_id, _, action = rest.partition("/")
            if not approval_id:
                return _error(404, "not_found", "missing approval id")
            if action == "approve":
                approval = await self.runtime.approve(approval_id)
                return Response(200, {"approval": _approval_data(approval)})
            if action == "deny":
                approval = await self.runtime.deny(approval_id)
                return Response(200, {"approval": _approval_data(approval)})
            return _error(404, "not_found", "unknown approval action")

        prefix = f"{BASE}/sessions/"
        if path.startswith(prefix):
            rest = path[len(prefix) :]
            session_id, _, tail = rest.partition("/")
            if not session_id:
                return _error(404, "not_found", "missing session id")
            if method == "GET" and tail == "turns":
                turns = await self.runtime.history(SessionId(session_id))
                turn_data = []
                for turn in turns:
                    turn_steps = await self.runtime.steps(
                        SessionId(session_id),
                        turn_id=turn.id,
                    )
                    turn_data.append(_turn_data(turn, steps=turn_steps))
                return Response(
                    200,
                    {
                        "session_id": session_id,
                        "turns": turn_data,
                    },
                )
            if method == "GET" and tail == "range-summaries":
                range_summaries = await self.runtime.range_summaries(SessionId(session_id))
                return Response(
                    200,
                    {
                        "session_id": session_id,
                        "summaries": [_range_data(summary) for summary in range_summaries],
                    },
                )
            if method == "POST" and tail == "range-summaries":
                return await self._range(session_id, body)
            if method == "GET" and tail == "line":
                tip = await self.runtime.line_tip(SessionId(session_id))
                turns = await self.runtime.line(SessionId(session_id))
                return Response(
                    200,
                    {
                        "session_id": session_id,
                        "tip": None if tip is None else str(tip),
                        "turns": [str(turn.id) for turn in turns],
                    },
                )
            if method == "POST" and tail == "line":
                return await self._line(session_id, body)
            if method == "GET" and tail == "context":
                settings = await self.runtime.context_settings(SessionId(session_id))
                return Response(200, {"context": _context_data(settings)})
            if method == "POST" and tail == "context":
                return await self._context(session_id, body)
            if method == "GET" and tail == "summaries":
                summaries = await self.runtime.summaries(SessionId(session_id))
                return Response(
                    200,
                    {
                        "session_id": session_id,
                        "summaries": [_dyn_data(summary) for summary in summaries],
                    },
                )
            if method == "POST" and tail.startswith("turns/") and tail.endswith("/edit"):
                turn_id = tail[len("turns/") : -len("/edit")]
                return await self._edit(session_id, turn_id, body)
            if method == "POST" and tail.startswith("turns/") and tail.endswith("/regenerate"):
                turn_id = tail[len("turns/") : -len("/regenerate")]
                return await self._regenerate(session_id, turn_id)
            if method == "POST" and tail.startswith("turns/") and tail.endswith("/summary"):
                turn_id = tail[len("turns/") : -len("/summary")]
                if not turn_id:
                    return _error(400, "bad_request", "missing turn id")
                return await self._summary(session_id, turn_id, body)
            if method == "POST" and tail == "messages":
                return await self._message(session_id, body)
            return _error(404, "not_found", "unknown session route")

        return _error(404, "not_found", "unknown route")

    async def _context(
        self,
        session_id: str,
        body: dict[str, Any] | None,
    ) -> Response:
        if body is None:
            return _error(400, "bad_request", "json body required")
        mode = body.get("mode")
        tail = body.get("raw_tail", 6)
        try:
            settings = ContextSettings(
                mode=ContextMode(str(mode)),
                raw_tail=int(tail),
            )
        except (TypeError, ValueError) as error:
            return _error(400, "bad_request", f"bad context settings: {error}")
        saved = await self.runtime.set_context(SessionId(session_id), settings)
        return Response(200, {"context": _context_data(saved)})

    async def _range(self, session_id: str, body: dict[str, Any] | None) -> Response:
        if body is None:
            return _error(400, "bad_request", "json body required")
        raw_turns = body.get("turns")
        ratio = body.get("ratio")
        if (
            not isinstance(raw_turns, list)
            or not raw_turns
            or not all(isinstance(turn, str) and turn for turn in raw_turns)
        ):
            return _error(400, "bad_request", "turns must be a non-empty list of ids")
        if isinstance(ratio, bool) or not isinstance(ratio, int | float):
            return _error(400, "bad_request", "ratio must be a number")
        summary = await self.runtime.summarize_range(
            SessionId(session_id),
            tuple(TurnId(turn) for turn in raw_turns),
            float(ratio),
        )
        return Response(200, {"summary": _range_data(summary)})

    async def _line(self, session_id: str, body: dict[str, Any] | None) -> Response:
        if body is None or not isinstance(body.get("tip"), str) or not body["tip"]:
            return _error(400, "bad_request", "tip must be a non-empty string")
        await self.runtime.set_line_tip(SessionId(session_id), TurnId(body["tip"]))
        tip = await self.runtime.line_tip(SessionId(session_id))
        return Response(200, {"session_id": session_id, "tip": tip})

    async def _edit(
        self,
        session_id: str,
        turn_id: str,
        body: dict[str, Any] | None,
    ) -> Response:
        if body is None or not isinstance(body.get("text"), str) or not body["text"].strip():
            return _error(400, "bad_request", "text must be a non-empty string")
        result = await self.runtime.edit(SessionId(session_id), TurnId(turn_id), body["text"])
        return self._chat_result(session_id, result)

    async def _regenerate(self, session_id: str, turn_id: str) -> Response:
        result = await self.runtime.regenerate(SessionId(session_id), TurnId(turn_id))
        return self._chat_result(session_id, result)

    def _chat_result(self, session_id: str, result: Any) -> Response:
        steps = tuple(getattr(result, "tool_steps", ()))
        return Response(
            200,
            {
                "session_id": session_id,
                "user": _turn_data(result.user_turn),
                "agent": _turn_data(result.agent_turn, steps=steps),
                "frame_id": result.frame_id,
                "usage": _usage_data(result.usage),
                "steps": [_step_data(step) for step in steps],
            },
        )

    async def _summary(
        self,
        session_id: str,
        turn_id: str,
        body: dict[str, Any] | None,
    ) -> Response:
        if body is None or not isinstance(body.get("text"), str) or not body["text"].strip():
            return _error(400, "bad_request", "text must be a non-empty string")
        summary = await self.runtime.write_summary(
            SessionId(session_id),
            TurnId(turn_id),
            body["text"],
        )
        return Response(200, {"summary": _dyn_data(summary)})

    async def _create_session(self, body: dict[str, Any] | None) -> Response:
        if body is None:
            return _error(400, "bad_request", "json body required")
        role = body.get("role")
        cwd = body.get("cwd")
        project = body.get("project")
        approval_id = body.get("approval_id")
        if approval_id is not None and not isinstance(approval_id, str):
            return _error(400, "bad_request", "approval_id must be a string or null")
        if not isinstance(role, str) or not role.strip():
            return _error(400, "bad_request", "role must be a non-empty string")
        if not isinstance(cwd, str) or not cwd.strip():
            return _error(400, "bad_request", "cwd must be a non-empty string")
        if project is not None and not isinstance(project, str):
            return _error(400, "bad_request", "project must be a string or null")
        mode_raw = body.get("context_mode", ContextMode.DYNAMIC.value)
        try:
            context_mode = ContextMode(str(mode_raw))
        except ValueError:
            return _error(400, "bad_request", "bad context_mode")
        turns = _positive_int(body.get("budget_turns"), "budget_turns")
        tokens = _positive_int(body.get("budget_tokens"), "budget_tokens")
        if turns is False or tokens is False:
            return _error(400, "bad_request", "budgets must be positive integers or null")
        budget = None if turns is None and tokens is None else Budget(turns=turns, tokens_in=tokens)
        session = await self.runtime.create_session(
            role,
            cwd=cwd,
            project=project,
            context_mode=context_mode,
            budget=budget,
            approval_id=approval_id,
        )
        return Response(201, {"session": _session_data(session)})

    async def stream(
        self,
        session_id: str,
        body: dict[str, Any] | None,
    ) -> AsyncIterator[dict[str, Any]]:
        """SSE-события: user/delta/done/error; ошибки — данными, не статусом."""
        if body is None or not isinstance(body.get("text"), str) or not body["text"].strip():
            yield {"type": "error", "code": "bad_request", "message": "text required"}
            return
        approval_id = body.get("approval_id")
        if approval_id is not None and (
            not isinstance(approval_id, str) or not approval_id.strip()
        ):
            yield {
                "type": "error",
                "code": "bad_request",
                "message": "approval_id must be a non-empty string or null",
            }
            return
        try:
            attachments = _parse_attachments(body.get("attachments"))
            blocks = _parse_blocks(body.get("blocks"))
        except (TypeError, ValueError) as error:
            yield {
                "type": "error",
                "code": "bad_request",
                "message": f"bad attachments/blocks: {error}",
            }
            return
        try:
            async for event in self.runtime.stream(
                SessionId(session_id),
                body["text"],
                approval_id=approval_id,
                blocks=blocks,
                attachments=attachments,
            ):
                if event.kind is StreamKind.USER and event.turn is not None:
                    yield {"type": "user", "turn": _turn_data(event.turn)}
                elif event.kind is StreamKind.DELTA:
                    yield {"type": "delta", "text": event.text}
                elif event.kind is StreamKind.TOOL_CALL and event.tool_call is not None:
                    yield {"type": "tool_call", "tool_call": _tool_call_data(event.tool_call)}
                elif event.kind is StreamKind.TOOL_RESULT and event.tool_result is not None:
                    yield {
                        "type": "tool_result",
                        "tool_call": (
                            None if event.tool_call is None else _tool_call_data(event.tool_call)
                        ),
                        "tool_result": _tool_result_data(event.tool_result),
                    }
                elif event.kind is StreamKind.DONE and event.turn is not None:
                    yield {
                        "type": "done",
                        "turn": _turn_data(event.turn),
                        "frame_id": event.frame_id,
                        "usage": _usage_data(event.usage),
                    }
                elif event.kind is StreamKind.ERROR:
                    payload: dict[str, Any] = {
                        "type": "error",
                        "code": event.stop_reason or "error",
                        "message": event.error or "stream error",
                    }
                    if event.approval_id is not None:
                        payload["approval_id"] = event.approval_id
                    if event.stop_reason is not None:
                        payload["stop_reason"] = event.stop_reason
                    yield payload
        except AgentError as error:
            payload = {
                "type": "error",
                "code": error.code.value,
                "message": str(error),
            }
            approval_id = getattr(error, "approval_id", None)
            if approval_id is not None:
                payload["approval_id"] = approval_id
            yield payload

    async def _message(self, session_id: str, body: dict[str, Any] | None) -> Response:
        if body is None:
            return _error(400, "bad_request", "json body required")
        text = body.get("text")
        if not isinstance(text, str) or not text.strip():
            return _error(400, "bad_request", "text must be a non-empty string")
        approval_id = body.get("approval_id")
        if approval_id is not None and (
            not isinstance(approval_id, str) or not approval_id.strip()
        ):
            return _error(400, "bad_request", "approval_id must be a non-empty string or null")
        try:
            attachments = _parse_attachments(body.get("attachments"))
            blocks = _parse_blocks(body.get("blocks"))
        except (TypeError, ValueError) as error:
            return _error(400, "bad_request", f"bad attachments/blocks: {error}")
        result = await self.runtime.send(
            SessionId(session_id),
            text,
            actor=Actor.USER,
            approval_id=approval_id,
            blocks=blocks,
            attachments=attachments,
        )
        steps = tuple(getattr(result, "tool_steps", ()))
        return Response(
            200,
            {
                "session_id": session_id,
                "user": _turn_data(result.user_turn),
                "agent": _turn_data(result.agent_turn, steps=steps),
                "frame_id": result.frame_id,
                "usage": _usage_data(result.usage),
                "steps": [_step_data(step) for step in steps],
            },
        )


def _positive_int(value: object, name: str) -> int | None | bool:
    if value is None:
        return None
    if isinstance(value, bool) or not isinstance(value, int) or value < 1:
        return False
    return value


def accepts_api(value: str | None) -> bool:
    """Заголовок версии API; без него клиент не говорит на нашем языке."""
    return value == API_VERSION


__all__ = [
    "API_HEADER",
    "API_VERSION",
    "APPROVAL_REQUIRED_STATUS",
    "BASE",
    "ENDPOINTS",
    "AgentApi",
    "Response",
    "accepts_api",
]
