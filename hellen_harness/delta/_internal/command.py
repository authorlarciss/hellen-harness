"""CommandResponder: responder как внешний процесс (JSON stdin/stdout).

Протокол: процесс получает JSON `{version, prompt, session, user, role,
history}` и обязан вернуть JSON `{"text": "..."}`. Это шов для модели/ACP:
рантайм не знает, что внутри, и не требует сетевых ключей.
"""

from __future__ import annotations

import asyncio
import json
import os
import subprocess
from collections.abc import AsyncIterator
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from hellen_harness.psi.contracts.alpha import (
    ChatRequest,
    ResponderError,
    ResponderReply,
    StreamChunk,
    TokenUsage,
)


@dataclass(frozen=True, slots=True)
class CommandResponder:
    """Запустить команду на каждый чат-цикл."""

    command: tuple[str, ...]
    timeout: float = 60.0
    cwd: Path | None = None
    env: dict[str, str] | None = None

    def __post_init__(self) -> None:
        if not self.command or not all(part for part in self.command):
            raise ValueError("responder command must be a non-empty list")
        if self.timeout <= 0:
            raise ValueError("responder timeout must be positive")

    async def respond(self, request: ChatRequest) -> ResponderReply:
        return await asyncio.to_thread(self._respond, request)

    async def stream(self, request: ChatRequest) -> AsyncIterator[StreamChunk]:
        reply = await self.respond(request)
        yield StreamChunk(text=reply.text, usage=reply.usage)

    def _respond(self, request: ChatRequest) -> ResponderReply:
        payload = {
            "version": 1,
            "prompt": request.prompt,
            "session": str(request.session.id),
            "user": {"id": str(request.user_turn.id), "text": request.user_turn.text},
            "role": {"id": str(request.role.id), "address": str(request.role.address)},
            "history": [
                {"author": turn.author.value, "text": turn.text} for turn in request.history
            ],
        }
        env = dict(os.environ)
        if self.env:
            env.update(self.env)
        try:
            completed = subprocess.run(  # noqa: S603 - команда задана конфигом
                list(self.command),
                input=json.dumps(payload, ensure_ascii=False).encode("utf-8"),
                capture_output=True,
                timeout=self.timeout,
                cwd=self.cwd,
                env=env,
                check=False,
            )
        except subprocess.TimeoutExpired as error:
            raise ResponderError(f"responder timeout after {self.timeout}s") from error
        if completed.returncode != 0:
            stderr = completed.stderr.decode("utf-8", "replace").strip()
            raise ResponderError(f"responder exited {completed.returncode}: {stderr[:500]}")
        try:
            data: Any = json.loads(completed.stdout)
        except json.JSONDecodeError as error:
            raise ResponderError("responder returned invalid JSON") from error
        if not isinstance(data, dict) or not isinstance(data.get("text"), str):
            raise ResponderError("responder must return {'text': str}")
        text = str(data["text"]).strip()
        if not text:
            raise ResponderError("responder returned empty text")
        usage = None
        raw_usage = data.get("usage")
        if isinstance(raw_usage, dict):
            try:
                usage = TokenUsage(
                    prompt_tokens=int(raw_usage["prompt_tokens"]),
                    completion_tokens=int(raw_usage["completion_tokens"]),
                    total_tokens=int(raw_usage["total_tokens"]),
                )
            except (KeyError, TypeError, ValueError) as error:
                raise ResponderError("responder returned bad usage") from error
        return ResponderReply(text=text, usage=usage)


__all__ = ["CommandResponder"]
