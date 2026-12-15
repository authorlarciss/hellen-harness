"""tau/psi: сборка рантайма."""

from __future__ import annotations

from pathlib import Path

from hellen_harness.psi.bootstrap import build_runtime
from hellen_harness.psi.contracts.alpha import RoleSpec


async def test_build_runtime_creates_role_schema(tmp_path: Path) -> None:
    runtime = await build_runtime(tmp_path / "ledger", tmp_path / "model")
    role = await runtime.put_role(RoleSpec(id="role-dev", model="echo"))
    assert role.id == "role-dev"
    assert role.kind == "role"
