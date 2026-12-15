"""CLI рантайма: роли, политики, сессии и echo-чат."""

from __future__ import annotations

import argparse
import asyncio
import os
import shlex
import sys
from collections.abc import Awaitable, Callable
from pathlib import Path
from typing import Any

from hellen_alphabet.psi.contracts.alpha import Actor
from hellen_ledger.psi.contracts.alpha import Budget, ContextMode, SessionId, TurnId

from hellen_harness.psi.contracts.alpha import (
    ApprovalRequiredError,
    ContextSettings,
    PolicySpec,
    RoleSpec,
)
from hellen_harness.psi.contracts.delta import AgentResolver, IResponder
from hellen_harness.psi.contracts.mu import __version__

DEFAULT_LEDGER = Path(".hellen/ledger")
DEFAULT_MODEL = Path(".hellen/model")

#: Сборщик рантайма передаёт композиционный корень (`psi`), а не CLI.
RuntimeFactory = Callable[[Path, Path, IResponder | None], Awaitable[Any]]


def _parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(prog="hellen-harness", description="рантайм Hellenic")
    parser.add_argument("--ledger-root", type=Path, default=DEFAULT_LEDGER)
    parser.add_argument("--model-root", type=Path, default=DEFAULT_MODEL)

    commands = parser.add_subparsers(dest="command", required=True)

    role = commands.add_parser("role")
    role_commands = role.add_subparsers(dest="role_command", required=True)
    role_add = role_commands.add_parser("add", help="создать/обновить роль")
    role_add.add_argument("--id", required=True)
    role_add.add_argument("--model", required=True)
    role_add.add_argument("--tool", action="append", default=[])
    role_add.add_argument("--max-depth", type=int, default=0)
    role_add.add_argument("--budget-turns", type=int, default=None)
    role_add.add_argument("--budget-tokens", type=int, default=None)
    role_add.add_argument("--persona", default="")
    role_add.add_argument("--cwd", default="")
    role_add.add_argument("--no-interrupt", action="store_true")
    role_add.add_argument("--extends", default=None)
    role_commands.add_parser("list", help="список ролей")

    policy = commands.add_parser("policy")
    policy_commands = policy.add_subparsers(dest="policy_command", required=True)
    policy_add = policy_commands.add_parser("add", help="создать/обновить политику")
    policy_add.add_argument("--id", required=True)
    policy_add.add_argument("--role", required=True)
    policy_add.add_argument("--actor", choices=[actor.value for actor in Actor], default="user")
    policy_add.add_argument("--deny", action="store_true")
    policy_add.add_argument("--requires-approval", action="store_true")
    policy_add.add_argument("--budget-turns", type=int, default=None)
    policy_add.add_argument("--budget-tokens", type=int, default=None)

    session = commands.add_parser("session")
    session_commands = session.add_subparsers(dest="session_command", required=True)
    session_create = session_commands.add_parser("create", help="создать сессию")
    session_create.add_argument("--role", required=True)
    session_create.add_argument("--cwd", required=True)
    session_create.add_argument("--project", default=None)
    session_create.add_argument(
        "--context-mode",
        choices=[mode.value for mode in ContextMode],
        default=ContextMode.DYNAMIC.value,
    )
    session_create.add_argument("--budget-turns", type=int, default=None)
    session_create.add_argument("--budget-tokens", type=int, default=None)
    session_create.add_argument("--approval", default=None)
    session_commands.add_parser("list", help="список сессий")

    chat = commands.add_parser("chat", help="один чат-цикл")
    chat.add_argument("--session", required=True)
    chat.add_argument("text")

    history = commands.add_parser("history", help="турны сессии")
    history.add_argument("--session", required=True)

    summary = commands.add_parser("summary")
    summary_commands = summary.add_subparsers(dest="summary_command", required=True)
    summary_write = summary_commands.add_parser("write", help="agent-выжимка турна")
    summary_write.add_argument("--session", required=True)
    summary_write.add_argument("--turn", required=True)
    summary_write.add_argument("--text", required=True)
    summary_list = summary_commands.add_parser("list", help="активные выжимки")
    summary_list.add_argument("--session", required=True)

    context = commands.add_parser("context")
    context_commands = context.add_subparsers(dest="context_command", required=True)
    context_get = context_commands.add_parser("get")
    context_get.add_argument("--session", required=True)
    context_set = context_commands.add_parser("set")
    context_set.add_argument("--session", required=True)
    context_set.add_argument("--mode", choices=("dynamic", "static"), required=True)
    context_set.add_argument("--raw-tail", type=int, default=6)

    edit = commands.add_parser("edit", help="новая ветка user-турна")
    edit.add_argument("--session", required=True)
    edit.add_argument("--turn", required=True)
    edit.add_argument("--text", required=True)

    regenerate = commands.add_parser("regenerate", help="новая ветка agent-турна")
    regenerate.add_argument("--session", required=True)
    regenerate.add_argument("--turn", required=True)

    line = commands.add_parser("line")
    line_commands = line.add_subparsers(dest="line_command", required=True)
    line_get = line_commands.add_parser("get")
    line_get.add_argument("--session", required=True)
    line_set = line_commands.add_parser("set")
    line_set.add_argument("--session", required=True)
    line_set.add_argument("--tip", required=True)

    range_summary = commands.add_parser("range-summary")
    range_commands = range_summary.add_subparsers(dest="range_command", required=True)
    range_create = range_commands.add_parser("create")
    range_create.add_argument("--session", required=True)
    range_create.add_argument("--turns", required=True, help="TurnId через запятую")
    range_create.add_argument("--ratio", type=float, required=True)
    range_list = range_commands.add_parser("list")
    range_list.add_argument("--session", required=True)

    approval = commands.add_parser("approval")
    approval_commands = approval.add_subparsers(dest="approval_command", required=True)
    approval_commands.add_parser("list", help="список approval")
    for action in ("approve", "deny"):
        item = approval_commands.add_parser(action)
        item.add_argument("--id", required=True)
        if action == "deny":
            item.add_argument("--reason", default="")

    serve = commands.add_parser("serve", help="HTTP API для AgentPanel")
    serve.add_argument("--host", default="127.0.0.1")
    serve.add_argument("--port", type=int, default=8767)
    serve.add_argument("--token", default=os.environ.get("HELLEN_HARNESS_TOKEN"))
    serve.add_argument("--rate-limit", type=int, default=60)
    serve.add_argument(
        "--responder",
        choices=("echo", "command", "http"),
        default=None,
        help="echo (по умолчанию), внешняя команда или HTTP",
    )
    serve.add_argument(
        "--responder-command",
        default=None,
        help="внешний responder: JSON stdin/stdout",
    )
    serve.add_argument("--responder-url", default=None, help="OpenAI-совместимый URL")
    serve.add_argument("--responder-model", default=None, help="имя модели")
    serve.add_argument(
        "--responder-key",
        default=os.environ.get("HELLEN_HARNESS_MODEL_KEY"),
        help="Bearer-ключ модели",
    )
    serve.add_argument("--responder-timeout", type=float, default=60.0)
    return parser


async def _run(namespace: argparse.Namespace, runtime_factory: RuntimeFactory) -> int:
    namespace.ledger_root.mkdir(parents=True, exist_ok=True)
    namespace.model_root.mkdir(parents=True, exist_ok=True)

    responder: IResponder | None = None
    if namespace.command == "serve":
        mode = namespace.responder
        if mode is None:
            mode = "command" if namespace.responder_command else "echo"
        resolver = AgentResolver()
        if mode == "command":
            if not namespace.responder_command:
                print("--responder command requires --responder-command", file=sys.stderr)
                return 2
            parts = tuple(shlex.split(namespace.responder_command))
            if not parts:
                print("empty --responder-command", file=sys.stderr)
                return 2
            responder = resolver.make_command_responder(parts, timeout=namespace.responder_timeout)
        elif mode == "http":
            if namespace.responder_command:
                print("--responder http conflicts with --responder-command", file=sys.stderr)
                return 2
            if not namespace.responder_url or not namespace.responder_model:
                print(
                    "--responder http requires --responder-url/--responder-model", file=sys.stderr
                )
                return 2
            responder = resolver.make_http_responder(
                namespace.responder_url,
                namespace.responder_model,
                api_key=namespace.responder_key,
                timeout=namespace.responder_timeout,
            )
        elif namespace.responder_command:
            print("--responder echo conflicts with --responder-command", file=sys.stderr)
            return 2
    runtime = await runtime_factory(namespace.ledger_root, namespace.model_root, responder)

    if namespace.command == "role" and namespace.role_command == "add":
        role = await runtime.put_role(
            RoleSpec(
                id=namespace.id,
                model=namespace.model,
                tools=tuple(namespace.tool),
                max_depth=namespace.max_depth,
                interrupt=not namespace.no_interrupt,
                budget_turns=namespace.budget_turns,
                budget_tokens=namespace.budget_tokens,
                persona=namespace.persona,
                cwd=namespace.cwd,
                extends=namespace.extends,
            )
        )
        print(f"{role.id}\t{role.address}\trev={role.rev}")
        return 0
    if namespace.command == "role" and namespace.role_command == "list":
        for role in await runtime.list_roles():
            print(f"{role.id}\t{role.address}\trev={role.rev}")
        return 0
    if namespace.command == "policy" and namespace.policy_command == "add":
        policy = await runtime.put_policy(
            PolicySpec(
                id=namespace.id,
                role=namespace.role,
                actor=Actor(namespace.actor),
                allow=not namespace.deny,
                requires_approval=namespace.requires_approval,
                budget_turns=namespace.budget_turns,
                budget_tokens=namespace.budget_tokens,
            )
        )
        print(f"{policy.id}\t{policy.address}\trev={policy.rev}")
        return 0
    if namespace.command == "session" and namespace.session_command == "create":
        try:
            session = await runtime.create_session(
                namespace.role,
                cwd=namespace.cwd,
                project=namespace.project,
                context_mode=ContextMode(namespace.context_mode),
                budget=Budget(turns=namespace.budget_turns, tokens_in=namespace.budget_tokens),
                approval_id=namespace.approval,
            )
        except ApprovalRequiredError as error:
            print(f"approval_required\t{error.approval_id}", file=sys.stderr)
            return 3
        print(f"{session.id}\t{session.role}\trole_rev={session.role_rev}")
        return 0
    if namespace.command == "session" and namespace.session_command == "list":
        for session in await runtime.list_sessions():
            print(f"{session.id}\t{session.role}\t{session.cwd}")
        return 0
    if namespace.command == "chat":
        result = await runtime.send(namespace.session, namespace.text)
        print(f"user: {result.user_turn.text}")
        print(f"agent: {result.agent_turn.text}")
        print(f"frame: {result.frame_id}")
        return 0
    if namespace.command == "history":
        for turn in await runtime.history(SessionId(namespace.session)):
            print(f"{turn.author}\t{turn.id}\t{turn.text}")
        return 0
    if namespace.command == "summary" and namespace.summary_command == "write":
        summary = await runtime.write_summary(
            SessionId(namespace.session),
            TurnId(namespace.turn),
            namespace.text,
        )
        print(f"{summary.id}\t{summary.static_turn_id}\t{summary.text}")
        return 0
    if namespace.command == "summary" and namespace.summary_command == "list":
        for summary in await runtime.summaries(SessionId(namespace.session)):
            print(f"{summary.id}\t{summary.static_turn_id}\t{summary.text}")
        return 0
    if namespace.command == "context" and namespace.context_command == "get":
        settings = await runtime.context_settings(SessionId(namespace.session))
        print(f"{settings.mode.value}\t{settings.raw_tail}")
        return 0
    if namespace.command == "edit":
        result = await runtime.edit(
            SessionId(namespace.session),
            TurnId(namespace.turn),
            namespace.text,
        )
        print(f"{result.user_turn.id}\t{result.agent_turn.id}\t{result.frame_id}")
        return 0
    if namespace.command == "regenerate":
        result = await runtime.regenerate(
            SessionId(namespace.session),
            TurnId(namespace.turn),
        )
        print(f"{result.user_turn.id}\t{result.agent_turn.id}\t{result.frame_id}")
        return 0
    if namespace.command == "range-summary" and namespace.range_command == "create":
        turn_ids = tuple(TurnId(part) for part in namespace.turns.split(",") if part)
        summary = await runtime.summarize_range(
            SessionId(namespace.session),
            turn_ids,
            namespace.ratio,
        )
        print(f"{summary.id}\t{summary.ratio}\t{summary.text}")
        return 0
    if namespace.command == "range-summary" and namespace.range_command == "list":
        for summary in await runtime.range_summaries(SessionId(namespace.session)):
            print(f"{summary.id}\t{summary.ratio}\t{summary.text}")
        return 0
    if namespace.command == "line" and namespace.line_command == "get":
        tip = await runtime.line_tip(SessionId(namespace.session))
        turns = await runtime.line(SessionId(namespace.session))
        print(f"{tip or '-'}\t{','.join(str(turn.id) for turn in turns)}")
        return 0
    if namespace.command == "line" and namespace.line_command == "set":
        await runtime.set_line_tip(SessionId(namespace.session), TurnId(namespace.tip))
        print(f"{namespace.tip}")
        return 0
    if namespace.command == "context" and namespace.context_command == "set":
        settings = await runtime.set_context(
            SessionId(namespace.session),
            ContextSettings(
                mode=ContextMode(namespace.mode),
                raw_tail=namespace.raw_tail,
            ),
        )
        print(f"{settings.mode.value}\t{settings.raw_tail}")
        return 0
    if namespace.command == "approval" and namespace.approval_command == "list":
        for approval in await runtime.list_approvals():
            print(
                f"{approval.id}\t{approval.status.value}\t{approval.role}\t"
                f"{approval.actor.value}\t{approval.cwd}"
            )
        return 0
    if namespace.command == "approval" and namespace.approval_command == "approve":
        approval = await runtime.approve(namespace.id)
        print(f"{approval.id}\t{approval.status.value}")
        return 0
    if namespace.command == "approval" and namespace.approval_command == "deny":
        approval = await runtime.deny(namespace.id, namespace.reason)
        print(f"{approval.id}\t{approval.status.value}")
        return 0
    if namespace.command == "serve":
        from hellen_harness.gamma.public.http_server import serve

        server = serve(
            runtime,
            host=namespace.host,
            port=namespace.port,
            token=namespace.token,
            rate_limit=namespace.rate_limit,
        )
        print(f"hellen-harness: http://{namespace.host}:{namespace.port}/api/v1/agent/")
        try:
            server.serve_forever()
        except KeyboardInterrupt:
            return 0
        finally:
            server.server_close()
        return 0
    return 2


def main(
    argv: list[str] | None = None,
    *,
    runtime_factory: RuntimeFactory | None = None,
) -> int:
    args = list(sys.argv[1:] if argv is None else argv)
    if args and args[0] in {"-v", "--version"}:
        print(__version__)
        return 0
    if runtime_factory is None:
        print("runtime factory is required (run via hellen-harness)", file=sys.stderr)
        return 2
    return asyncio.run(_run(_parser().parse_args(args), runtime_factory))


if __name__ == "__main__":
    raise SystemExit(main())
