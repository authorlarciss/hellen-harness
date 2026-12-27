"""tau/psi: interruptible AgentOrchestrator wait UX tests."""

from __future__ import annotations

import asyncio
from collections.abc import AsyncIterator
from pathlib import Path
from typing import Any, cast

import pytest

from hellen_harness.psi.bootstrap import build_runtime
from hellen_harness.psi.contracts.alpha import (
    AgentResult,
    AgentStatus,
    AgentWaitOutcome,
    AgentWaitResult,
    ChatRequest,
    ResponderReply,
    RoleSpec,
    StreamChunk,
)
from hellen_harness.psi.core import AgentRuntime

NOW = None


class GateResponder:
    def __init__(self) -> None:
        self.child_started = asyncio.Event()
        self.release_child = asyncio.Event()
        self.child_cancelled = False

    async def respond(self, request: ChatRequest) -> ResponderReply:
        if request.user_turn.text == "child-task":
            self.child_started.set()
            try:
                await self.release_child.wait()
            except asyncio.CancelledError:
                self.child_cancelled = True
                raise
            return ResponderReply(text="child-done")
        return ResponderReply(text=f"echo: {request.user_turn.text}")

    async def stream(self, request: ChatRequest) -> AsyncIterator[StreamChunk]:
        yield StreamChunk(text="ok")


async def _runtime(tmp_path: Path, responder: GateResponder) -> AgentRuntime:
    runtime = await build_runtime(
        tmp_path / "ledger",
        tmp_path / "model",
        responder=responder,
    )
    await runtime.put_role(RoleSpec(id="role-parent", model="echo", persona="lead"))
    await runtime.put_role(RoleSpec(id="role-child", model="echo", persona="worker"))
    return runtime


async def _start_gated(
    tmp_path: Path,
) -> tuple[AgentRuntime, GateResponder, str]:
    responder = GateResponder()
    runtime = await _runtime(tmp_path, responder)
    parent = await runtime.create_session("role-parent", cwd="/work")
    handle = await runtime.start_agent(parent.id, "role-child", "child-task")
    await asyncio.wait_for(responder.child_started.wait(), timeout=2.0)
    return runtime, responder, handle.agent_id


async def test_wait_interruptible_completed_outcome_and_legacy_wait(
    tmp_path: Path,
) -> None:
    responder = GateResponder()
    runtime = await _runtime(tmp_path, responder)
    parent = await runtime.create_session("role-parent", cwd="/work")
    handle = await runtime.start_agent(parent.id, "role-child", "child-task")
    await asyncio.wait_for(responder.child_started.wait(), timeout=2.0)

    wait_task = asyncio.create_task(runtime.wait_interruptible(handle.agent_id, timeout_s=2.0))
    await asyncio.sleep(0.01)
    assert not wait_task.done()
    assert runtime.agent_status(handle.agent_id) is AgentStatus.RUNNING
    responder.release_child.set()

    outcome = await wait_task
    assert isinstance(outcome, AgentWaitResult)
    assert outcome.outcome is AgentWaitOutcome.COMPLETED
    assert outcome.outcome.value == "completed"
    assert outcome.completed is True
    assert outcome.timed_out is False
    assert outcome.interrupted is False
    assert outcome.status is AgentStatus.DONE
    assert outcome.agent_id == handle.agent_id
    assert outcome.result is not None
    assert isinstance(outcome.result, AgentResult)
    assert outcome.result.text == "child-done"
    assert outcome.result.status is AgentStatus.DONE
    assert runtime.agent_status(handle.agent_id) is AgentStatus.DONE

    # Even if wake event is set after completion, wait returns completed.
    late_wake = asyncio.Event()
    late_wake.set()
    again = await runtime.wait_interruptible(
        handle.agent_id,
        timeout_s=2.0,
        wake_event=late_wake,
    )
    assert again.outcome is AgentWaitOutcome.COMPLETED
    assert again.result is not None and again.result.text == "child-done"

    # Legacy wait without wake_event keeps returning AgentResult/None.
    legacy = await runtime.wait_agent(handle.agent_id, timeout_s=2.0)
    assert isinstance(legacy, AgentResult)
    assert legacy.text == "child-done"


async def test_wait_interruptible_timeout_keeps_agent_running_and_result(
    tmp_path: Path,
) -> None:
    runtime, responder, handle_id = await _start_gated(tmp_path)

    timed_out = await runtime.wait_interruptible(handle_id, timeout_s=0.02)
    assert timed_out.outcome is AgentWaitOutcome.TIMEOUT
    assert timed_out.timed_out is True
    assert timed_out.completed is False
    assert timed_out.interrupted is False
    assert timed_out.result is None
    assert timed_out.status is AgentStatus.RUNNING
    assert runtime.agent_status(handle_id) is AgentStatus.RUNNING
    assert not responder.child_cancelled
    assert not responder.release_child.is_set()

    legacy_timeout = await runtime.wait_agent(handle_id, timeout_s=0.02)
    assert legacy_timeout is None
    assert runtime.agent_status(handle_id) is AgentStatus.RUNNING

    # The subagent keeps working and repeated wait receives the result.
    responder.release_child.set()
    final = await runtime.wait_interruptible(handle_id, timeout_s=2.0)
    assert final.outcome is AgentWaitOutcome.COMPLETED
    assert final.status is AgentStatus.DONE
    assert final.result is not None
    assert final.result.text == "child-done"
    assert not responder.child_cancelled


async def test_wait_interruptible_input_wake_does_not_stop_subagent(
    tmp_path: Path,
) -> None:
    runtime, responder, handle_id = await _start_gated(tmp_path)

    wake = asyncio.Event()
    wait_task = asyncio.create_task(
        runtime.wait_interruptible(
            handle_id,
            timeout_s=5.0,
            wake_event=wake,
        )
    )
    await asyncio.sleep(0.02)
    wake.set()
    outcome = await asyncio.wait_for(wait_task, timeout=1.0)
    assert outcome.outcome is AgentWaitOutcome.INTERRUPTED
    assert outcome.interrupted is True
    assert outcome.result is None
    assert outcome.status is AgentStatus.RUNNING
    assert runtime.agent_status(handle_id) is AgentStatus.RUNNING
    assert not responder.child_cancelled
    assert not responder.release_child.is_set()

    # Repeated wait without wake event still receives eventual result.
    responder.release_child.set()
    second = await runtime.wait_interruptible(handle_id, timeout_s=2.0)
    assert second.outcome is AgentWaitOutcome.COMPLETED
    assert second.result is not None
    assert second.result.text == "child-done"

    # input_event alias and AgentRuntime wrapper paths.
    responder2 = GateResponder()
    runtime2 = await _runtime(tmp_path / "second", responder2)
    parent2 = await runtime2.create_session("role-parent", cwd="/work")
    handle2 = await runtime2.start_agent(parent2.id, "role-child", "child-task")
    await asyncio.wait_for(responder2.child_started.wait(), timeout=2.0)
    input_event = asyncio.Event()
    wait2 = asyncio.create_task(
        runtime2.wait_agent_interruptible(
            handle2.agent_id,
            timeout_s=5.0,
            input_event=input_event,
        )
    )
    await asyncio.sleep(0.02)
    input_event.set()
    outcome2 = await wait2
    assert outcome2.outcome is AgentWaitOutcome.INTERRUPTED
    assert outcome2.status is AgentStatus.RUNNING
    responder2.release_child.set()
    # wait_agent with wake_event returns outcome DTO too.
    fresh_event = asyncio.Event()
    legacy_with_wake = await runtime2.wait_agent(
        handle2.agent_id,
        timeout_s=2.0,
        wake_event=fresh_event,
    )
    assert isinstance(legacy_with_wake, AgentWaitResult)
    assert legacy_with_wake.outcome is AgentWaitOutcome.COMPLETED
    assert legacy_with_wake.result is not None
    assert legacy_with_wake.result.text == "child-done"

    # Already-set wake event interrupts immediately while agent stays running.
    responder3 = GateResponder()
    runtime3 = await _runtime(tmp_path / "third", responder3)
    parent3 = await runtime3.create_session("role-parent", cwd="/work")
    handle3 = await runtime3.start_agent(parent3.id, "role-child", "child-task")
    await asyncio.wait_for(responder3.child_started.wait(), timeout=2.0)
    preset = asyncio.Event()
    preset.set()
    immediate = await runtime3.wait_interruptible(
        handle3.agent_id,
        timeout_s=2.0,
        wake_event=preset,
    )
    assert immediate.outcome is AgentWaitOutcome.INTERRUPTED
    assert immediate.status is AgentStatus.RUNNING
    assert runtime3.agent_status(handle3.agent_id) is AgentStatus.RUNNING
    responder3.release_child.set()
    final3 = await runtime3.wait_interruptible(handle3.agent_id, timeout_s=2.0)
    assert final3.outcome is AgentWaitOutcome.COMPLETED


async def test_wait_interruptible_cancellation_and_stop_semantics(
    tmp_path: Path,
) -> None:
    runtime, responder, handle_id = await _start_gated(tmp_path)
    never = asyncio.Event()
    waiter = asyncio.create_task(
        runtime.wait_interruptible(
            handle_id,
            timeout_s=5.0,
            wake_event=never,
        )
    )
    await asyncio.sleep(0.02)
    waiter.cancel()
    with pytest.raises(asyncio.CancelledError):
        await waiter
    assert runtime.agent_status(handle_id) is AgentStatus.RUNNING
    assert not responder.child_cancelled
    assert not responder.release_child.is_set()

    # Agent still completes and later wait gets the result.
    responder.release_child.set()
    completed = await runtime.wait_interruptible(handle_id, timeout_s=2.0)
    assert completed.outcome is AgentWaitOutcome.COMPLETED
    assert completed.result is not None
    assert completed.result.text == "child-done"

    # Stop while wait_interruptible is active resolves completed/STOPPED.
    responder2 = GateResponder()
    runtime2 = await _runtime(tmp_path / "stop", responder2)
    parent2 = await runtime2.create_session("role-parent", cwd="/work")
    handle2 = await runtime2.start_agent(parent2.id, "role-child", "child-task")
    await asyncio.wait_for(responder2.child_started.wait(), timeout=2.0)
    wait_task = asyncio.create_task(runtime2.wait_interruptible(handle2.agent_id, timeout_s=5.0))
    await asyncio.sleep(0.02)
    stopped_status = await runtime2.stop_agent(handle2.agent_id)
    assert stopped_status is AgentStatus.STOPPED
    outcome = await asyncio.wait_for(wait_task, timeout=2.0)
    assert outcome.outcome is AgentWaitOutcome.COMPLETED
    assert outcome.status is AgentStatus.STOPPED
    assert outcome.result is not None
    assert outcome.result.status is AgentStatus.STOPPED
    assert responder2.child_cancelled is True

    # Wake-interrupted then stop: still no result loss / stop gets explicit status.
    responder3 = GateResponder()
    runtime3 = await _runtime(tmp_path / "stop2", responder3)
    parent3 = await runtime3.create_session("role-parent", cwd="/work")
    handle3 = await runtime3.start_agent(parent3.id, "role-child", "child-task")
    await asyncio.wait_for(responder3.child_started.wait(), timeout=2.0)
    wake = asyncio.Event()
    wake_task = asyncio.create_task(
        runtime3.wait_interruptible(
            handle3.agent_id,
            timeout_s=5.0,
            wake_event=wake,
        )
    )
    await asyncio.sleep(0.02)
    wake.set()
    interrupted = await wake_task
    assert interrupted.outcome is AgentWaitOutcome.INTERRUPTED
    assert await runtime3.stop_agent(handle3.agent_id) is AgentStatus.STOPPED
    after_stop = await runtime3.wait_interruptible(handle3.agent_id, timeout_s=1.0)
    assert after_stop.outcome is AgentWaitOutcome.COMPLETED
    assert after_stop.status is AgentStatus.STOPPED
    assert after_stop.result is not None
    assert after_stop.result.status is AgentStatus.STOPPED


async def test_wait_interruptible_validation_and_outcome_helpers(
    tmp_path: Path,
) -> None:
    runtime, responder, handle_id = await _start_gated(tmp_path)
    for bad_timeout in (0, -1, True, "1"):
        with pytest.raises(ValueError, match="timeout_s"):
            await runtime.wait_interruptible(
                handle_id,
                timeout_s=bad_timeout,  # type: ignore[arg-type]
            )
    outcome = AgentWaitResult(
        outcome=AgentWaitOutcome.TIMEOUT,
        status=AgentStatus.RUNNING,
        result=None,
        agent_id=handle_id,
    )
    assert outcome.outcome is AgentWaitOutcome.TIMEOUT
    assert outcome.status is AgentStatus.RUNNING
    assert outcome.timed_out is True
    with pytest.raises(ValueError):
        AgentWaitResult(
            outcome=cast(Any, "bogus"),
            status=AgentStatus.RUNNING,
        )
    responder.release_child.set()
    await runtime.wait_interruptible(handle_id, timeout_s=2.0)
