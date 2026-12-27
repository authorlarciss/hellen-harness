"""tau/beta: read-only lsp.query stdio LSP client/tool tests."""

from __future__ import annotations

import asyncio
import json
import sys
from pathlib import Path
from typing import Any

import pytest

from hellen_harness.beta.public.lsp import (
    DEFAULT_LSP_TIMEOUT_S,
    LspClient,
    LspConfig,
    LspQueryTool,
    LspRpcError,
    LspServerConfig,
    LspTimeoutError,
    LspTool,
    LspUnavailableError,
    StdioLspClient,
)
from hellen_harness.psi.bootstrap import build_runtime
from hellen_harness.psi.contracts.alpha import (
    PolicyDeniedError,
    ToolCall,
    ToolContext,
    ToolRisk,
)
from hellen_harness.psi.contracts.beta import ToolDispatcher, ToolRegistry

SCRIPT = Path(__file__).with_name("lsp_fake_server.py")


def _log(path: Path) -> list[dict[str, Any]]:
    if not path.exists():
        return []
    return [
        json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()
    ]


def _pid_alive(pid: int) -> bool:
    stat_path = Path(f"/proc/{pid}/stat")
    if not stat_path.exists():
        return False
    try:
        state = stat_path.read_text(encoding="utf-8").split()[2]
    except (OSError, IndexError):
        return False
    return state != "Z"


async def _wait_dead(pid: int, timeout: float = 3.0) -> bool:
    deadline = asyncio.get_running_loop().time() + timeout
    while asyncio.get_running_loop().time() < deadline:
        if not _pid_alive(pid):
            return True
        await asyncio.sleep(0.05)
    return not _pid_alive(pid)


async def _wait_for(predicate: Any, *, timeout: float = 2.0) -> bool:
    deadline = asyncio.get_running_loop().time() + timeout
    while asyncio.get_running_loop().time() < deadline:
        if predicate():
            return True
        await asyncio.sleep(0.02)
    return bool(predicate())


def _workspace(tmp_path: Path) -> Path:
    workspace = tmp_path / "workspace"
    workspace.mkdir()
    (workspace / "a.py").write_text("one\ntwo\nthree\n", encoding="utf-8")
    return workspace


def _server(
    tmp_path: Path,
    workspace: Path,
    *,
    spec: dict[str, Any] | None = None,
    timeout_s: float = 3.0,
    name: str = "lsp",
) -> tuple[LspServerConfig, Path, Path]:
    spec_path = tmp_path / f"{name}.json"
    pid_file = tmp_path / f"{name}.pid"
    log_file = tmp_path / f"{name}.log"
    spec_path.write_text(json.dumps(spec or {}), encoding="utf-8")
    config = LspServerConfig(
        server_id=name,
        command=[sys.executable, str(SCRIPT)],
        args=[str(pid_file), str(log_file), str(spec_path)],
        env={"FAKE_LSP_ENV": "1"},
        cwd=workspace,
        root=workspace,
        timeout_s=timeout_s,
    )
    return config, pid_file, log_file


def _ctx(
    workspace: Path,
    *,
    scopes: frozenset[str] = frozenset({"lsp.read"}),
    metadata: dict[str, Any] | None = None,
) -> ToolContext:
    return ToolContext(
        scopes=scopes,
        cwd=str(workspace),
        metadata=metadata or {},
    )


def test_lsp_config_spec_validation_and_unavailable(tmp_path: Path) -> None:
    workspace = _workspace(tmp_path)
    config = LspServerConfig(
        server_id="py",
        command=["python", "-m", "example"],
        args=["--stdio"],
        env={"API_TOKEN": "super-secret"},
        cwd=workspace,
        root=workspace,
        timeout_s=1.5,
        language_id="python",
        initialization_options={"setting": True},
    )
    assert config.server_id == "py"
    assert config.command == ("python", "-m", "example", "--stdio")
    assert config.args == ("--stdio",)
    assert config.env == {"API_TOKEN": "super-secret"}
    assert config.cwd == workspace
    assert config.root == workspace
    assert config.timeout_s == 1.5
    assert "super-secret" not in repr(config)
    mapped = LspServerConfig.from_mapping(
        {
            "name": "mapped",
            "command": ["true"],
            "root": str(workspace),
            "timeout_s": 2,
            "languageId": "python",
        }
    )
    assert mapped.server_id == "mapped"
    assert mapped.language_id == "python"
    assert mapped.root == workspace
    assert LspConfig is LspServerConfig
    assert LspClient is StdioLspClient
    assert LspTool is LspQueryTool

    with pytest.raises(ValueError, match="server_id"):
        LspServerConfig(command=["true"])
    with pytest.raises(ValueError, match="command"):
        LspServerConfig(server_id="x")
    with pytest.raises(ValueError, match="command"):
        LspServerConfig(server_id="x", command=[])
    with pytest.raises(ValueError, match="timeout"):
        LspServerConfig(server_id="x", command=["true"], timeout_s=0)
    with pytest.raises(ValueError, match="env"):
        LspServerConfig(server_id="x", command=["true"], env=["bad"])  # type: ignore[arg-type]
    with pytest.raises(ValueError, match="language_id"):
        LspServerConfig(server_id="x", command=["true"], language_id=" ")
    with pytest.raises(ValueError, match="initialization_options"):
        LspServerConfig(
            server_id="x",
            command=["true"],
            initialization_options=["bad"],  # type: ignore[arg-type]
        )

    manifest = LspQueryTool.manifest
    spec = manifest.specs[0]
    assert spec.name == "lsp.query"
    assert spec.risk is ToolRisk.READ
    assert spec.scopes == ("lsp.read",)
    assert spec.requires_approval is False
    assert spec.idempotent is True
    assert spec.timeout_s == DEFAULT_LSP_TIMEOUT_S
    assert spec.metadata["lsp"] is True
    assert "1-based" in spec.description
    schema = spec.input_schema
    assert set(schema["properties"]) >= {
        "method",
        "path",
        "position",
        "line",
        "column",
        "character",
        "query",
        "include_declaration",
    }
    assert schema["required"] == ["method"]
    assert "1-based" in schema["properties"]["position"]["description"]
    assert schema["additionalProperties"] is False
    configured_tool = LspQueryTool(config)
    assert configured_tool.timeout_s == 1.5
    assert configured_tool.manifest.specs[0].timeout_s == 1.5

    with pytest.raises(ValueError, match="config or server"):
        LspQueryTool(config, server=config)
    with pytest.raises(ValueError, match="config or lsp_config"):
        LspQueryTool(config, lsp_config=config)
    with pytest.raises(ValueError, match="config or client"):
        LspQueryTool(config, client=StdioLspClient(config))
    with pytest.raises(ValueError, match="LSP config"):
        LspQueryTool("not-config")  # type: ignore[arg-type]

    unavailable_tool = LspQueryTool()
    ctx = _ctx(workspace)
    result = asyncio.run(
        unavailable_tool.call(
            {
                "method": "definition",
                "path": "a.py",
                "position": {"line": 1, "column": 1},
            },
            ctx,
        )
    )
    assert result.ok is False
    assert result.error_code == "unavailable"
    assert "unavailable" in (result.error or "").lower()

    bad_config = LspServerConfig(
        server_id="missing",
        command=[str(tmp_path / "does-not-exist")],
        root=workspace,
        timeout_s=1.0,
    )
    bad_tool = LspQueryTool(bad_config)
    bad_result = asyncio.run(
        bad_tool.call(
            {
                "method": "definition",
                "path": "a.py",
                "position": {"line": 1, "column": 1},
            },
            ctx,
        )
    )
    assert bad_result.ok is False
    assert bad_result.error_code == "unavailable"


async def test_lsp_tool_workspace_confinement_and_position_validation(
    tmp_path: Path,
) -> None:
    workspace = _workspace(tmp_path)
    outside = tmp_path / "outside.py"
    outside.write_text("outside\n", encoding="utf-8")
    link = workspace / "escape_link.py"
    link.symlink_to(outside)
    config, pid_file, log_file = _server(tmp_path, workspace)
    tool = LspQueryTool(config)
    ctx = _ctx(workspace)
    try:
        escape_cases = [
            {"method": "definition", "path": "../outside.py", "position": {"line": 1, "column": 1}},
            {"method": "definition", "path": str(outside), "position": {"line": 1, "column": 1}},
            {
                "method": "definition",
                "path": "escape_link.py",
                "position": {"line": 1, "column": 1},
            },
        ]
        for arguments in escape_cases:
            result = await tool.call(arguments, ctx)
            assert result.ok is False
            assert result.error_code == "permission_denied"
            assert "escapes workspace root" in (result.error or "")
        # Validation failures must not spawn the language server.
        assert not pid_file.exists()
        assert _log(log_file) == []

        invalid_cases: list[dict[str, Any]] = [
            {"path": "a.py", "position": {"line": 1, "column": 1}},
            {"method": "unknown", "path": "a.py"},
            {"method": "definition", "position": {"line": 1, "column": 1}},
            {"method": "definition", "path": "missing.py", "position": {"line": 1, "column": 1}},
            {"method": "definition", "path": "a.py"},
            {"method": "definition", "path": "a.py", "position": {"line": 0, "column": 1}},
            {"method": "definition", "path": "a.py", "position": {"line": 1, "column": 0}},
            {"method": "definition", "path": "a.py", "position": {"line": -1, "column": 1}},
            {"method": "definition", "path": "a.py", "position": {"line": True, "column": 1}},
            {"method": "definition", "path": "a.py", "position": {"line": 1.5, "column": 1}},
            {"method": "definition", "path": "a.py", "position": {"line": 1}},
            {"method": "definition", "path": "a.py", "position": [1]},
            {"method": "definition", "path": "a.py", "position": "1:1"},
            {"method": "definition", "path": "a.py", "line": 0, "column": 1},
            {"method": "workspace/symbol"},
            {"method": "workspace/symbol", "query": " "},
        ]
        for arguments in invalid_cases:
            result = await tool.call(arguments, ctx)
            assert result.ok is False, arguments
            assert result.error_code == "invalid_arguments", arguments
        assert not pid_file.exists()
        assert _log(log_file) == []
    finally:
        await tool.close()


async def test_lsp_tool_initialize_definition_references_hover_diagnostics_and_cleanup(
    tmp_path: Path,
) -> None:
    workspace = _workspace(tmp_path)
    diagnostics = [
        {
            "range": {
                "start": {"line": 0, "character": 0},
                "end": {"line": 0, "character": 3},
            },
            "severity": 1,
            "message": "unused variable",
            "source": "fake-lsp",
        },
        {
            "range": {
                "start": {"line": 1, "character": 0},
                "end": {"line": 1, "character": 3},
            },
            "severity": 2,
            "message": "style warning",
            "source": "fake-lsp",
        },
    ]
    config, pid_file, log_file = _server(
        tmp_path,
        workspace,
        spec={
            "server_requests_config": True,
            "hover": "Hover from fake LSP",
            "diagnostics": diagnostics,
            "references": [
                {"path": "a.py", "line": 0, "character": 0},
                {"path": "other.py", "line": 1, "character": 2},
            ],
        },
    )
    tool = LspQueryTool(config)
    ctx = _ctx(workspace)
    source = workspace / "a.py"
    uri = source.as_uri()
    try:
        definition = await tool.call(
            {
                "method": "definition",
                "path": "a.py",
                "position": {"line": 2, "column": 3},
            },
            ctx,
        )
        assert definition.ok is True
        output = definition.output
        assert isinstance(output, dict)
        assert output["method"] == "definition"
        assert output["path"] == str(source)
        assert output["uri"] == uri
        assert output["position"] == {"line": 2, "column": 3}
        assert isinstance(output["result"], list)
        assert len(output["locations"]) == 1
        location = output["locations"][0]
        assert location["uri"].endswith("/other.py")
        assert location["path"].endswith("/other.py")
        assert location["line"] == 2
        assert location["column"] == 3

        assert await _wait_for(pid_file.exists)
        assert await _wait_for(
            lambda: any(
                entry.get("kind") == "response" and entry.get("id") == 900
                for entry in _log(log_file)
            )
        )
        entries = _log(log_file)
        initialize = next(entry for entry in entries if entry.get("method") == "initialize")
        params = initialize["params"]
        assert params["rootUri"] == workspace.as_uri()
        assert params["rootPath"] == str(workspace)
        assert params["workspaceFolders"][0]["uri"] == workspace.as_uri()
        assert params["processId"]
        assert params["capabilities"]["textDocument"]["definition"]
        assert any(
            entry.get("kind") == "notification" and entry.get("method") == "initialized"
            for entry in entries
        )
        config_response = next(
            entry for entry in entries if entry.get("kind") == "response" and entry.get("id") == 900
        )
        assert config_response["result"] == [None]
        did_open = next(entry for entry in entries if entry.get("method") == "textDocument/didOpen")
        text_document = did_open["params"]["textDocument"]
        assert text_document["uri"] == uri
        assert text_document["languageId"] == "python"
        assert text_document["version"] == 1
        assert text_document["text"] == source.read_text(encoding="utf-8")
        definition_request = next(
            entry for entry in entries if entry.get("method") == "textDocument/definition"
        )
        assert definition_request["params"]["position"] == {
            "line": 1,
            "character": 2,
        }

        references = await tool.call(
            {
                "method": "textDocument/references",
                "path": "a.py",
                "line": 2,
                "column": 3,
                "include_declaration": False,
            },
            ctx,
        )
        assert references.ok is True
        refs_output = references.output
        assert isinstance(refs_output, dict)
        assert refs_output["include_declaration"] is False
        assert len(refs_output["locations"]) == 2
        assert refs_output["locations"][0]["uri"].endswith("/a.py")
        assert refs_output["locations"][1]["uri"].endswith("/other.py")

        hover = await tool.call(
            {
                "method": "hover",
                "path": str(source),
                "position": [1, 1],
            },
            ctx,
        )
        assert hover.ok is True
        hover_output = hover.output
        assert isinstance(hover_output, dict)
        assert hover_output["text"] == "Hover from fake LSP"
        assert hover_output["contents"]["kind"] == "markdown"
        assert hover_output["hover"]["range"]["start"] == {
            "line": 0,
            "character": 0,
        }

        diagnostics_result = await tool.call(
            {"method": "diagnostics", "path": "a.py"},
            ctx,
        )
        assert diagnostics_result.ok is True
        diagnostics_output = diagnostics_result.output
        assert isinstance(diagnostics_output, dict)
        assert diagnostics_output["count"] == 2
        assert diagnostics_output["diagnostics"] == diagnostics
        assert diagnostics_output["items"] == diagnostics

        symbols = await tool.call(
            {"method": "workspace/symbol", "query": "Thing"},
            ctx,
        )
        assert symbols.ok is True
        symbol_output = symbols.output
        assert isinstance(symbol_output, dict)
        assert symbol_output["symbols"][0]["name"] == "Thing"
        entries = _log(log_file)
        assert next(entry for entry in entries if entry.get("method") == "textDocument/references")[
            "params"
        ]["context"] == {"includeDeclaration": False}
        assert next(entry for entry in entries if entry.get("method") == "textDocument/hover")[
            "params"
        ]["position"] == {"line": 0, "character": 0}
        assert (
            next(entry for entry in entries if entry.get("method") == "textDocument/diagnostic")[
                "params"
            ]["textDocument"]["uri"]
            == uri
        )
        assert next(entry for entry in entries if entry.get("method") == "workspace/symbol")[
            "params"
        ] == {"query": "Thing"}
        did_open_count = sum(
            1 for entry in entries if entry.get("method") == "textDocument/didOpen"
        )
        assert did_open_count == 1

        # Change notification when document content changes on disk.
        source.write_text("one\ntwo\nchanged\n", encoding="utf-8")
        changed = await tool.call(
            {
                "method": "hover",
                "path": "a.py",
                "position": {"line": 3, "column": 1},
            },
            ctx,
        )
        assert changed.ok is True
        entries = _log(log_file)
        did_change = next(
            entry for entry in entries if entry.get("method") == "textDocument/didChange"
        )
        assert did_change["params"]["textDocument"]["version"] == 2
        assert did_change["params"]["contentChanges"][0]["text"] == "one\ntwo\nchanged\n"
    finally:
        await tool.close()
    assert pid_file.exists()
    pid = int(pid_file.read_text(encoding="utf-8"))
    assert await _wait_dead(pid)
    entries = _log(log_file)
    assert any(entry.get("method") == "textDocument/didClose" for entry in entries)
    assert any(entry.get("method") == "shutdown" for entry in entries)
    assert any(entry.get("method") == "exit" for entry in entries)
    assert tool.client is None
    await tool.close()


async def test_lsp_diagnostics_publish_fallback(tmp_path: Path) -> None:
    workspace = _workspace(tmp_path)
    publish_item = {
        "range": {
            "start": {"line": 0, "character": 0},
            "end": {"line": 0, "character": 1},
        },
        "severity": 1,
        "message": "published diagnostic",
        "source": "fake-lsp",
    }
    config, _pid_file, log_file = _server(
        tmp_path,
        workspace,
        spec={
            "pull_diagnostics": False,
            "publish_on_open": True,
            "diagnostics": [publish_item],
        },
        name="publish",
    )
    tool = LspQueryTool(config)
    try:
        result = await tool.call(
            {"method": "diagnostics", "path": "a.py"},
            _ctx(workspace),
        )
        assert result.ok is True
        output = result.output
        assert isinstance(output, dict)
        assert output["count"] == 1
        assert output["diagnostics"] == [publish_item]
    finally:
        await tool.close()


async def test_lsp_timeout_cancel_cancellation_notifications_and_cleanup(
    tmp_path: Path,
) -> None:
    workspace = _workspace(tmp_path)
    config, pid_file, log_file = _server(
        tmp_path,
        workspace,
        spec={
            "slow_methods": {
                "textDocument/definition": 2.0,
                "textDocument/hover": 2.0,
            }
        },
        timeout_s=0.1,
        name="slow",
    )
    tool = LspQueryTool(config)
    ctx = _ctx(workspace)
    try:
        timed_out = await tool.call(
            {
                "method": "definition",
                "path": "a.py",
                "position": {"line": 1, "column": 1},
            },
            ctx,
        )
        assert timed_out.ok is False
        assert timed_out.error_code == "timeout"
        assert str(timed_out.status.value) == "unknown"
        assert "timed out" in (timed_out.error or "")
        assert await _wait_for(
            lambda: any(entry.get("method") == "$/cancelRequest" for entry in _log(log_file))
        )
        canceled_entries = [
            entry for entry in _log(log_file) if entry.get("method") == "$/cancelRequest"
        ]
        assert canceled_entries
        assert canceled_entries[0]["params"]["id"] in {
            entry.get("id")
            for entry in _log(log_file)
            if entry.get("method") == "textDocument/definition"
        }

        # Client remains usable after timeout; fast references still works.
        references = await tool.call(
            {
                "method": "references",
                "path": "a.py",
                "position": {"line": 1, "column": 1},
            },
            ctx,
        )
        assert references.ok is True

        task = asyncio.create_task(
            tool.call(
                {
                    "method": "hover",
                    "path": "a.py",
                    "position": {"line": 1, "column": 1},
                },
                ctx,
            )
        )
        assert await _wait_for(
            lambda: any(entry.get("method") == "textDocument/hover" for entry in _log(log_file))
        )
        task.cancel()
        with pytest.raises(asyncio.CancelledError):
            await task
        assert await _wait_for(
            lambda: (
                sum(1 for entry in _log(log_file) if entry.get("method") == "$/cancelRequest") >= 2
            )
        )
    finally:
        await tool.close()
    assert pid_file.exists()
    pid = int(pid_file.read_text(encoding="utf-8"))
    assert await _wait_dead(pid)
    entries = _log(log_file)
    assert any(entry.get("method") == "shutdown" for entry in entries)
    assert any(entry.get("method") == "exit" for entry in entries)


@pytest.mark.parametrize("client_api", [False, True])
async def test_lsp_client_direct_api_and_cleanup(
    tmp_path: Path,
    client_api: bool,
) -> None:
    workspace = _workspace(tmp_path)
    config, pid_file, log_file = _server(
        tmp_path,
        workspace,
        spec={"hover": "direct hover"},
        name=f"direct-{client_api}",
    )
    client = StdioLspClient(config)
    try:
        await client.start()
        info = await client.initialize(root=workspace)
        assert info["serverInfo"]["name"] == "fake-lsp"
        assert client.initialized is True
        assert client.pid is not None
        raw = await client.definition(workspace / "a.py", 1, 1)
        assert isinstance(raw, list)
        hover = await client.hover(workspace / "a.py", 1, 1)
        assert hover["contents"]["value"] == "direct hover"
        with pytest.raises(ValueError, match="1-based"):
            await client.definition(workspace / "a.py", 0, 1)
        with pytest.raises(LspRpcError) as rpc_error:
            # Fake server returns method-not-found for unknown methods.
            await client.request("textDocument/unknown", {})
        assert rpc_error.value.code == -32601
        # Direct API error classes stay exported and catchable.
        assert issubclass(LspTimeoutError, Exception)
        assert issubclass(LspUnavailableError, Exception)
        if client_api:
            assert client.closed is False
            assert client.failed is False
    finally:
        await client.close()
    assert await _wait_dead(int(pid_file.read_text(encoding="utf-8")))
    assert any(entry.get("method") == "shutdown" for entry in _log(log_file))


async def test_lsp_tool_registry_and_build_runtime_registration(tmp_path: Path) -> None:
    workspace = _workspace(tmp_path)
    config, pid_file, log_file = _server(
        tmp_path,
        workspace,
        spec={"hover": "registry hover"},
        timeout_s=1.25,
        name="registry",
    )
    tool = LspQueryTool(config)
    registry = ToolRegistry(builtins=[tool])
    assert "lsp.query" in registry
    spec = registry.get_spec("lsp.query")
    assert spec.risk is ToolRisk.READ
    assert spec.scopes == ("lsp.read",)
    assert spec.requires_approval is False
    assert spec.timeout_s == 1.25
    dispatcher = ToolDispatcher(registry)
    ctx = _ctx(workspace)
    with pytest.raises(PolicyDeniedError):
        await dispatcher.execute(
            ToolCall(
                id="c1",
                name="lsp.query",
                arguments={
                    "method": "hover",
                    "path": "a.py",
                    "position": {"line": 1, "column": 1},
                },
            ),
            _ctx(workspace, scopes=frozenset()),
        )
    result = await dispatcher.execute(
        ToolCall(
            id="c2",
            name="lsp.query",
            arguments={
                "method": "hover",
                "path": "a.py",
                "position": {"line": 1, "column": 1},
            },
        ),
        ctx,
    )
    assert result.ok is True
    assert result.output["text"] == "registry hover"
    await registry.aclose()
    assert await _wait_dead(int(pid_file.read_text(encoding="utf-8")))

    runtime = await build_runtime(
        tmp_path / "ledger",
        tmp_path / "model",
        lsp_server=config,
    )
    assert runtime.tool_registry is not None
    assert "lsp.query" in runtime.tool_registry
    runtime_spec = runtime.tool_registry.get_spec("lsp.query")
    assert runtime_spec.risk is ToolRisk.READ
    assert runtime_spec.scopes == ("lsp.read",)
    assert runtime_spec.requires_approval is False
    assert runtime_spec.timeout_s == 1.25
    await runtime.tool_registry.aclose()

    runtime_tool = await build_runtime(
        tmp_path / "ledger-tool",
        tmp_path / "model-tool",
        lsp_tool=LspQueryTool(config),
    )
    assert runtime_tool.tool_registry is not None
    assert "lsp.query" in runtime_tool.tool_registry
    await runtime_tool.tool_registry.aclose()
    with pytest.raises(ValueError, match="lsp_server or lsp_config"):
        await build_runtime(
            tmp_path / "ledger-conflict",
            tmp_path / "model-conflict",
            lsp_server=config,
            lsp_config=config,
        )
    assert log_file.exists()
