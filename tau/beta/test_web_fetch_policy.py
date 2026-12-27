"""tau/beta: allowlist-first WebFetchPolicy approval behavior."""

from __future__ import annotations

import threading
from collections.abc import Iterator
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from typing import Any

import pytest
from hellen_alphabet.psi.contracts.alpha import Actor

from hellen_harness.beta.public.web_tools import WebFetchPolicy, WebFetchTool
from hellen_harness.psi.bootstrap import build_runtime
from hellen_harness.psi.contracts.alpha import (
    ApprovalRequiredError,
    EchoTool,
    PolicyDeniedError,
    SessionId,
    ToolCall,
    ToolContext,
    ToolManifest,
    ToolPolicyDecision,
    ToolResult,
    ToolRisk,
    ToolSpec,
)
from hellen_harness.psi.contracts.beta import ToolDispatcher, ToolRegistry


class _Handler(BaseHTTPRequestHandler):
    daemon_threads = True

    def do_GET(self) -> None:  # noqa: N802
        body = b"plain web text"
        self.send_response(200)
        self.send_header("Content-Type", "text/plain; charset=utf-8")
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def log_message(self, format: str, *args: object) -> None:  # noqa: A002
        return


@pytest.fixture()
def web_base() -> Iterator[str]:
    server = ThreadingHTTPServer(("127.0.0.1", 0), _Handler)
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    try:
        yield f"http://127.0.0.1:{server.server_address[1]}"
    finally:
        server.shutdown()
        server.server_close()
        thread.join(timeout=5)


class AllowGate:
    def check(self, spec: ToolSpec, call: ToolCall, context: ToolContext) -> bool:
        return True


class RequireApprovalPolicy:
    def decide(self, spec: ToolSpec, call: ToolCall, context: ToolContext) -> ToolPolicyDecision:
        return ToolPolicyDecision(
            allowed=True,
            requires_approval=True,
            reason="base requires approval",
        )


class DenyPolicy:
    def decide(self, spec: ToolSpec, call: ToolCall, context: ToolContext) -> ToolPolicyDecision:
        return ToolPolicyDecision(allowed=False, reason="base denied")


class ApprovalTool:
    manifest = ToolManifest(
        name="approval.tool",
        description="tool needing approval",
        risk=ToolRisk.READ,
        requires_approval=True,
        scopes=("test.read",),
    )

    async def call(self, call: ToolCall, context: ToolContext) -> ToolResult:
        del call, context
        return ToolResult(ok=True, output={"ok": True})


def _spec() -> ToolSpec:
    return WebFetchTool.manifest.specs[0]


def _call(url: Any, *, name: str = "web.fetch") -> ToolCall:
    return ToolCall(id="c1", name=name, arguments={"url": url})


def _ctx() -> ToolContext:
    return ToolContext(scopes=frozenset({"web.read"}))


def test_web_fetch_policy_allowlist_approval_blocked_scheme_and_legacy() -> None:
    policy = WebFetchPolicy(allowed_hosts=("example.com", "*.ignored"))
    allowed = policy.decide(
        _spec(),
        _call("https://EXAMPLE.com./path"),
        _ctx(),
    )
    assert allowed.allowed is True
    assert allowed.requires_approval is False
    assert "allowlist" in allowed.reason
    subdomain = policy.decide(
        _spec(),
        _call("https://sub.example.com/path"),
        _ctx(),
    )
    assert subdomain.allowed is True
    assert subdomain.requires_approval is False

    outside = policy.decide(
        _spec(),
        _call("https://other.example.net/path"),
        _ctx(),
    )
    assert outside.allowed is True
    assert outside.requires_approval is True
    assert "approval" in outside.reason

    for no_allowlist in (WebFetchPolicy(), WebFetchPolicy(allowed_hosts=())):
        decision = no_allowlist.decide(
            _spec(),
            _call("https://example.com/path"),
            _ctx(),
        )
        assert decision.allowed is True
        assert decision.requires_approval is True

    blocked_policy = WebFetchPolicy(
        allowed_hosts=("example.com",),
        blocked_hosts=("blocked.example.com",),
    )
    blocked = blocked_policy.decide(
        _spec(),
        _call("https://blocked.example.com/secret"),
        _ctx(),
    )
    assert blocked.allowed is False
    assert "blocked" in blocked.reason
    # Blocked also beats allowlist and matches subdomains.
    blocked_sub = WebFetchPolicy(
        allowed_hosts=("example.com",),
        blocked_hosts=("example.com",),
    ).decide(
        _spec(),
        _call("https://sub.example.com/x"),
        _ctx(),
    )
    assert blocked_sub.allowed is False

    scheme_denied = policy.decide(
        _spec(),
        _call("file:///etc/passwd"),
        _ctx(),
    )
    assert scheme_denied.allowed is False
    assert "scheme" in scheme_denied.reason
    ftp_denied = policy.decide(
        _spec(),
        _call("ftp://example.com/file"),
        _ctx(),
    )
    assert ftp_denied.allowed is False
    assert "scheme" in ftp_denied.reason
    for bad_url in ("", "http://", "http://user:pass@example.com/", "http://example.com:bad"):
        decision = policy.decide(_spec(), _call(bad_url), _ctx())
        assert decision.allowed is False, bad_url

    # Non-web.fetch tools keep spec approval semantics (requires_approval=None).
    echo = EchoTool().manifest.specs[0]
    other = policy.decide(echo, _call("x", name="echo"), _ctx())
    assert other.allowed is True
    assert other.requires_approval is None

    # Explicit base policy is preserved/composed.
    denied = WebFetchPolicy(
        allowed_hosts=("example.com",),
        base_policy=DenyPolicy(),
    ).decide(_spec(), _call("https://example.com"), _ctx())
    assert denied.allowed is False
    assert "base denied" in denied.reason
    base_approval = WebFetchPolicy(
        allowed_hosts=("example.com",),
        base_policy=RequireApprovalPolicy(),
    ).decide(_spec(), _call("https://example.com"), _ctx())
    assert base_approval.allowed is True
    assert base_approval.requires_approval is True

    with pytest.raises(ValueError):
        WebFetchPolicy(allowed_hosts=[""])
    with pytest.raises(ValueError):
        WebFetchPolicy(allowed_schemes=("ftp",))


async def test_web_fetch_policy_dispatcher_allowlist_outside_deny_ssrf_and_gate(
    web_base: str,
) -> None:
    tool = WebFetchTool(
        allowed_schemes=("http",),
        allow_private=True,
    )
    registry = ToolRegistry(builtins=[tool])
    allowlisted = ToolDispatcher(
        registry,
        policy=WebFetchPolicy(allowed_hosts=("127.0.0.1",)),
    )
    result = await allowlisted.execute(
        _call(f"{web_base}/plain"),
        _ctx(),
    )
    assert result.ok is True
    assert result.output["text"] == "plain web text"

    # Outside allowlist -> approval required, not deny; approved call succeeds.
    outside = ToolDispatcher(
        registry,
        policy=WebFetchPolicy(allowed_hosts=("example.com",)),
    )
    with pytest.raises(ApprovalRequiredError):
        await outside.execute(_call(f"{web_base}/plain"), _ctx())
    approved = await outside.execute(
        _call(f"{web_base}/plain"),
        _ctx(),
        approval_gate=AllowGate(),
    )
    assert approved.ok is True
    assert approved.output["text"] == "plain web text"

    # No allowlist -> approval required for all hosts.
    no_allowlist = ToolDispatcher(registry, policy=WebFetchPolicy())
    with pytest.raises(ApprovalRequiredError):
        await no_allowlist.execute(_call(f"{web_base}/plain"), _ctx())
    no_allowlist_approved = await no_allowlist.execute(
        _call(f"{web_base}/plain"),
        _ctx(),
        approval_gate=AllowGate(),
    )
    assert no_allowlist_approved.ok is True

    # Blocked and invalid scheme are denied.
    blocked = ToolDispatcher(
        registry,
        policy=WebFetchPolicy(
            allowed_hosts=("127.0.0.1",),
            blocked_hosts=("127.0.0.1",),
        ),
    )
    with pytest.raises(PolicyDeniedError) as blocked_error:
        await blocked.execute(_call(f"{web_base}/plain"), _ctx())
    assert "blocked" in str(blocked_error.value)
    invalid_scheme = ToolDispatcher(
        registry,
        policy=WebFetchPolicy(allowed_hosts=("127.0.0.1",)),
    )
    with pytest.raises(PolicyDeniedError) as scheme_error:
        await invalid_scheme.execute(_call("file:///etc/passwd"), _ctx())
    assert "scheme" in str(scheme_error.value)

    # SSRF checks remain in WebFetchTool even when host is allowlisted.
    ssrf_tool = WebFetchTool(
        allowed_schemes=("http",),
        allow_private=False,
        resolver=lambda host, port: ("127.0.0.1",),
    )
    ssrf_dispatcher = ToolDispatcher(
        ToolRegistry(builtins=[ssrf_tool]),
        policy=WebFetchPolicy(allowed_hosts=("public.example",)),
    )
    ssrf = await ssrf_dispatcher.execute(
        _call("http://public.example/secret"),
        _ctx(),
    )
    assert ssrf.ok is False
    assert "SSRF" in (ssrf.error or "")

    # Existing base approval still applies (no silent weakening).
    composed = ToolDispatcher(
        registry,
        policy=WebFetchPolicy(
            allowed_hosts=("127.0.0.1",),
            base_policy=RequireApprovalPolicy(),
        ),
    )
    with pytest.raises(ApprovalRequiredError):
        await composed.execute(_call(f"{web_base}/plain"), _ctx())
    composed_ok = await composed.execute(
        _call(f"{web_base}/plain"),
        _ctx(),
        approval_gate=AllowGate(),
    )
    assert composed_ok.ok is True

    # Non-web tool spec approval is preserved when WebFetchPolicy doesn't apply.
    approval_dispatcher = ToolDispatcher(
        ToolRegistry(builtins=[ApprovalTool()]),
        policy=WebFetchPolicy(allowed_hosts=("example.com",)),
    )
    with pytest.raises(ApprovalRequiredError):
        await approval_dispatcher.execute(
            ToolCall(id="a1", name="approval.tool", arguments={}),
            ToolContext(scopes=frozenset({"test.read"})),
        )


async def test_web_fetch_policy_registry_specs_and_build_runtime_wiring(
    web_base: str,
    tmp_path: Any,
) -> None:
    spec = _spec()
    assert spec.name == "web.fetch"
    assert spec.risk is ToolRisk.NETWORK
    assert spec.scopes == ("web.read",)
    assert spec.requires_approval is False
    registry = ToolRegistry(builtins=[WebFetchTool()])
    assert registry.get("web.fetch").spec.name == "web.fetch"

    # Legacy runtime without web fetch parameters does not register web.fetch.
    legacy = await build_runtime(tmp_path / "legacy-ledger", tmp_path / "legacy-model")
    if legacy.tool_registry is not None:
        assert "web.fetch" not in legacy.tool_registry

    fetch_tool = WebFetchTool(
        allowed_schemes=("http",),
        allow_private=True,
    )
    runtime = await build_runtime(
        tmp_path / "ledger",
        tmp_path / "model",
        web_fetch_tool=fetch_tool,
        web_fetch_allowed_hosts=("127.0.0.1",),
    )
    assert runtime.tool_registry is not None
    assert "web.fetch" in runtime.tool_registry
    assert runtime.tool_registry.get_spec("web.fetch").risk is ToolRisk.NETWORK
    assert runtime.tool_loop is not None
    dispatcher = runtime.tool_loop.dispatcher
    ctx = ToolContext(
        actor=Actor.USER,
        scopes=frozenset({"web.read"}),
        session_id=SessionId("s1"),
        role="role-dev",
        cwd="/work",
    )
    allowlisted = await dispatcher.execute(
        ToolCall(
            id="rt-allow",
            name="web.fetch",
            arguments={"url": f"{web_base}/plain"},
        ),
        ctx,
    )
    assert allowlisted.ok is True
    assert allowlisted.output["text"] == "plain web text"

    # Outside allowlist triggers runtime approval gate (ApprovalRequiredError).
    outside_url = f"http://localhost:{web_base.rsplit(':', 1)[1]}/plain"
    with pytest.raises(ApprovalRequiredError):
        await dispatcher.execute(
            ToolCall(
                id="rt-outside",
                name="web.fetch",
                arguments={"url": outside_url},
            ),
            ctx,
        )

    # Allowed-hosts-only runtime auto-creates WebFetchTool with policy.
    allowed_only = await build_runtime(
        tmp_path / "ledger2",
        tmp_path / "model2",
        web_fetch_allowed_hosts=("example.com",),
    )
    assert allowed_only.tool_registry is not None
    assert "web.fetch" in allowed_only.tool_registry
    assert allowed_only.tool_loop is not None
    with pytest.raises(PolicyDeniedError):
        await allowed_only.tool_loop.dispatcher.execute(
            ToolCall(
                id="rt-scheme",
                name="web.fetch",
                arguments={"url": "file:///etc/passwd"},
            ),
            ctx,
        )
