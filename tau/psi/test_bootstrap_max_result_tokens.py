"""tau/psi: build_runtime propagates max_result_tokens into ToolLoop."""

from __future__ import annotations

from pathlib import Path

from hellen_storage.psi.contracts.delta import MemoryBlobStore

from hellen_harness.psi.bootstrap import build_runtime


async def test_build_runtime_max_result_tokens_wired_and_default(tmp_path: Path) -> None:
    runtime = await build_runtime(
        tmp_path / "ledger-a",
        tmp_path / "model-a",
        blob_store=MemoryBlobStore(),
        max_result_tokens=123,
    )
    assert runtime.tool_loop is not None
    assert runtime.tool_loop.max_result_tokens == 123

    default_runtime = await build_runtime(
        tmp_path / "ledger-b",
        tmp_path / "model-b",
        blob_store=MemoryBlobStore(),
    )
    assert default_runtime.tool_loop is not None
    assert default_runtime.tool_loop.max_result_tokens == 4000
