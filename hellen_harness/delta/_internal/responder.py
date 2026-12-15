"""Echo-responder: доказывает цикл без модели и сети."""

from __future__ import annotations

from collections.abc import AsyncIterator

from hellen_harness.psi.contracts.alpha import ChatRequest, ResponderReply, StreamChunk


class EchoResponder:
    """Детерминированный ответ: `echo: <текст>`."""

    async def respond(self, request: ChatRequest) -> ResponderReply:
        return ResponderReply(text=f"echo: {request.user_turn.text}")

    async def stream(self, request: ChatRequest) -> AsyncIterator[StreamChunk]:
        text = (await self.respond(request)).text
        for start in range(0, len(text), 8):
            yield StreamChunk(text=text[start : start + 8])


__all__ = ["EchoResponder"]
