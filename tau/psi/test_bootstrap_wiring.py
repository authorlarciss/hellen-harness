"""tau/psi: build_runtime wiring for MCP adapters and BrowserTool."""

from __future__ import annotations

from pathlib import Path
from typing import cast

from hellen_harness.beta.public.browser import BrowserTool
from hellen_harness.beta.public.mcp import McpToolAdapter
from hellen_harness.psi.bootstrap import build_runtime
from hellen_harness.psi.contracts.alpha import (
    EchoTool,
    ToolManifest,
    ToolRisk,
    ToolSpec,
)
from hellen_harness.psi.contracts.beta import ToolRegistry


class FakeMcpAdapter:
    is_mcp_adapter = True

    def __init__(self, tool_name: str) -> None:
        self.tool_name = tool_name
        self.close_calls = 0
        self.discover_calls = 0
        self._discovered = True
        self.manifest = ToolManifest(
            name="mcp",
            description="fake MCP adapter",
            tools=(
                ToolSpec(
                    name=tool_name,
                    description="fake MCP tool",
                    risk=ToolRisk.EXECUTE,
                    requires_approval=True,
                    scopes=("mcp.fake",),
                    input_schema={"type": "object"},
                    metadata={"mcp": True, "untrusted": True},
                ),
            ),
        )

    async def discover(self) -> tuple[ToolSpec, ...]:
        self.discover_calls += 1
        return self.manifest.specs

    async def close(self) -> None:
        self.close_calls += 1


class FakeBrowserDriver:
    def __init__(self) -> None:
        self.close_calls = 0

    async def close(self) -> None:
        self.close_calls += 1


async def test_build_runtime_registers_mcp_and_browser_tools_and_closes(
    tmp_path: Path,
) -> None:
    adapter = FakeMcpAdapter("mcp.demo.echo-tool")
    driver = FakeBrowserDriver()
    browser = BrowserTool(driver=driver, allowed_domains=("*",))
    runtime = await build_runtime(
        tmp_path / "ledger",
        tmp_path / "model",
        mcp_adapters=(cast(McpToolAdapter, adapter),),
        browser_tool=browser,
    )
    assert runtime.tool_registry is not None
    assert runtime.tool_loop is not None
    assert runtime.model_registry is not None
    names = {spec.name for spec in runtime.tool_registry.tools}
    assert {
        "archive",
        "echo",
        "workspace.read",
        "mcp.demo.echo-tool",
        "browser.navigate",
        "browser.snapshot",
        "browser.click",
        "browser.type",
        "browser.read_text",
        "browser.screenshot",
        "browser.close",
    } <= names
    assert "shell.exec" not in names
    assert "image.read" not in names

    mcp_spec = runtime.tool_registry.get_spec("mcp.demo.echo-tool")
    assert mcp_spec.scopes == ("mcp.fake",)
    assert mcp_spec.requires_approval is True
    assert mcp_spec.metadata["untrusted"] is True
    browser_spec = runtime.tool_registry.get_spec("browser.navigate")
    assert browser_spec.scopes == ("browser",)
    assert browser_spec.requires_approval is True
    assert browser_spec.risk is ToolRisk.NETWORK

    # Discovery is already done; build_runtime again would re-use discovered adapter.
    assert adapter.discover_calls == 0
    await runtime.tool_registry.aclose()
    assert adapter.close_calls == 1
    assert driver.close_calls == 1
    await runtime.tool_registry.aclose()
    assert adapter.close_calls == 1
    assert driver.close_calls == 1


async def test_build_runtime_discovers_adapter_and_handles_duplicate_names(
    tmp_path: Path,
) -> None:
    first = FakeMcpAdapter("mcp.dup.tool")
    second = FakeMcpAdapter("mcp.dup.tool")
    first._discovered = False
    second._discovered = False
    browser = BrowserTool(driver=FakeBrowserDriver(), allowed_domains=("*",))
    runtime = await build_runtime(
        tmp_path / "ledger",
        tmp_path / "model",
        mcp_adapters=[cast(McpToolAdapter, first), cast(McpToolAdapter, second)],
        browser_tool=browser,
    )
    assert runtime.tool_registry is not None
    assert first.discover_calls == 1
    assert second.discover_calls == 1
    assert "mcp.dup.tool" in runtime.tool_registry
    assert any("duplicate" in item.reason for item in runtime.tool_registry.rejected)
    await runtime.tool_registry.aclose()
    assert first.close_calls == 1
    assert second.close_calls == 1


async def test_build_runtime_registry_override_is_preserved(tmp_path: Path) -> None:
    adapter = FakeMcpAdapter("mcp.demo.echo-tool")
    adapter._discovered = False
    browser = BrowserTool(driver=FakeBrowserDriver(), allowed_domains=("*",))
    custom = ToolRegistry(builtins=[EchoTool()])
    runtime = await build_runtime(
        tmp_path / "ledger",
        tmp_path / "model",
        tool_registry=custom,
        mcp_adapters=[cast(McpToolAdapter, adapter)],
        browser_tool=browser,
    )
    assert runtime.tool_registry is custom
    assert [spec.name for spec in custom.tools] == ["echo"]
    assert adapter.discover_calls == 0
    assert browser not in set(getattr(custom, "_closeables", ()))
    assert runtime.tool_loop is not None

    # Empty registry follows existing fallback-to-builtins behavior and includes extras.
    empty = ToolRegistry(builtins=[])
    fallback = await build_runtime(
        tmp_path / "ledger2",
        tmp_path / "model2",
        tool_registry=empty,
        mcp_adapters=[cast(McpToolAdapter, adapter)],
        browser_tool=browser,
    )
    assert fallback.tool_registry is not None
    assert "mcp.demo.echo-tool" in fallback.tool_registry
    assert "browser.navigate" in fallback.tool_registry
