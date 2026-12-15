"""tau/beta: approval как объект модели."""

from __future__ import annotations

import pytest
from hellen_alphabet.psi.contracts.alpha import Actor
from hellen_ledger.psi.contracts.alpha import ContextMode
from hellen_storage.psi.contracts.delta import StorageResolver

from hellen_harness.beta.public.approvals import ApprovalRepository
from hellen_harness.psi.contracts.alpha import ApprovalStatus, PolicyDeniedError


async def repository() -> ApprovalRepository:
    approvals = ApprovalRepository(StorageResolver().make_memory_storage())
    await approvals.ensure_schema()
    return approvals


async def test_request_reuses_pending_and_approves() -> None:
    approvals = await repository()
    first = await approvals.request(
        role="hellen://axis/entity/r",
        actor=Actor.USER,
        cwd="/work",
        project="p",
        context_mode=ContextMode.DYNAMIC,
    )
    second = await approvals.request(
        role="hellen://axis/entity/r",
        actor=Actor.USER,
        cwd="/work",
        project="p",
        context_mode=ContextMode.DYNAMIC,
    )
    assert first.id == second.id
    assert first.status is ApprovalStatus.PENDING

    approved = await approvals.approve(first.id)
    assert approved.status is ApprovalStatus.APPROVED
    assert approved.decided_by == "user"

    consumed = await approvals.consume(first.id)
    assert consumed.status is ApprovalStatus.CONSUMED
    assert (await approvals.list_approvals())[0].status is ApprovalStatus.CONSUMED


async def test_deny_and_duplicate_decision() -> None:
    approvals = await repository()
    pending = await approvals.request(
        role="hellen://axis/entity/r",
        actor=Actor.USER,
        cwd="/work",
        project=None,
        context_mode=ContextMode.DYNAMIC,
    )
    denied = await approvals.deny(pending.id, reason="no")
    assert denied.status is ApprovalStatus.DENIED
    with pytest.raises(PolicyDeniedError):
        await approvals.approve(pending.id)


async def test_find_pending_respects_project_and_mode() -> None:
    approvals = await repository()
    await approvals.request(
        role="hellen://axis/entity/r",
        actor=Actor.USER,
        cwd="/work",
        project="p",
        context_mode=ContextMode.DYNAMIC,
    )
    assert (
        await approvals.find_pending(
            role="hellen://axis/entity/r",
            actor=Actor.USER,
            cwd="/work",
            project="other",
            context_mode=ContextMode.DYNAMIC,
        )
        is None
    )
    assert (
        await approvals.find_pending(
            role="hellen://axis/entity/r",
            actor=Actor.USER,
            cwd="/work",
            project="p",
            context_mode=ContextMode.STATIC,
        )
        is None
    )
