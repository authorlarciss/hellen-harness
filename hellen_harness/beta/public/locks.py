"""Долгоживущий lease сессии с фоновым heartbeat."""

from __future__ import annotations

import asyncio
import contextlib
from collections.abc import Callable
from datetime import UTC, datetime
from types import TracebackType

from hellen_harness.psi.contracts.alpha import ClientId, Lease, SessionId
from hellen_harness.psi.contracts.delta import ISessionLog


def _clock() -> datetime:
    return datetime.now(UTC)


class SessionLeaseKeeper:
    """Захватить lease сессии, продлевать его и освободить в `__aexit__`.

    Нужен для turn-ов длиннее TTL: heartbeat идёт в фоне, пока операция
    (включая streaming) выполняется.
    """

    def __init__(
        self,
        log: ISessionLog,
        session_id: SessionId,
        *,
        client_id: ClientId,
        host: str,
        pid: int,
        lease_ttl: int = 900,
        heartbeat_interval_s: float = 60.0,
        clock: Callable[[], datetime] = _clock,
        participant_id: str | None = None,
    ) -> None:
        if participant_id is not None:
            if not isinstance(participant_id, str) or not participant_id.strip():
                raise ValueError("participant_id must be a non-empty string or None")
            if participant_id != participant_id.strip() or any(
                character.isspace() for character in participant_id
            ):
                raise ValueError("participant_id must not contain whitespace")
        if isinstance(lease_ttl, bool) or not isinstance(lease_ttl, int) or lease_ttl <= 0:
            raise ValueError("lease_ttl must be a positive integer")
        if heartbeat_interval_s <= 0:
            raise ValueError("heartbeat_interval_s must be positive")
        if heartbeat_interval_s >= lease_ttl:
            raise ValueError("heartbeat_interval_s must be less than lease_ttl")
        self._log = log
        self._session_id = session_id
        self._client_id = client_id
        self._host = host
        self._pid = pid
        self._lease_ttl = lease_ttl
        self._heartbeat_interval_s = heartbeat_interval_s
        self._clock = clock
        self._participant_id = participant_id
        self._lease: Lease | None = None
        self._task: asyncio.Task[None] | None = None
        self._heartbeat_error: BaseException | None = None

    @property
    def lease(self) -> Lease | None:
        return self._lease

    @property
    def participant_id(self) -> str | None:
        return self._participant_id

    async def __aenter__(self) -> SessionLeaseKeeper:
        self._lease = await self._log.acquire(
            self._session_id,
            client_id=self._client_id,
            host=self._host,
            pid=self._pid,
            ttl_seconds=self._lease_ttl,
            now=self._clock(),
            participant_id=self._participant_id,
        )
        self._task = asyncio.create_task(self._heartbeat_loop())
        return self

    async def __aexit__(
        self,
        exc_type: type[BaseException] | None,
        exc: BaseException | None,
        tb: TracebackType | None,
    ) -> bool:
        task = self._task
        self._task = None
        if task is not None:
            task.cancel()
            with contextlib.suppress(asyncio.CancelledError):
                await task

        release_error: BaseException | None = None
        try:
            await self._log.release(
                self._session_id,
                client_id=self._client_id,
                now=self._clock(),
                participant_id=self._participant_id,
            )
        except BaseException as error:  # noqa: BLE001 - сохраняем для диагностики
            release_error = error

        if exc_type is None:
            if self._heartbeat_error is not None:
                raise self._heartbeat_error
            if release_error is not None:
                raise release_error
        return False

    async def _heartbeat_loop(self) -> None:
        try:
            while True:
                await asyncio.sleep(self._heartbeat_interval_s)
                await self._log.heartbeat(
                    self._session_id,
                    client_id=self._client_id,
                    now=self._clock(),
                    participant_id=self._participant_id,
                )
        except asyncio.CancelledError:
            raise
        except BaseException as error:  # noqa: BLE001 - пробрасываем в __aexit__
            self._heartbeat_error = error


__all__ = ["SessionLeaseKeeper"]
