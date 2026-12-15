"""tau/gamma: HTTP-сервер рантайма и заголовок версии."""

from __future__ import annotations

import asyncio
import json
import threading
from collections.abc import Iterator
from http.client import HTTPConnection
from pathlib import Path
from urllib.error import HTTPError
from urllib.request import Request, urlopen

import pytest
from hellen_ledger.psi.contracts.alpha import Session

from hellen_harness.gamma.public.http_server import serve
from hellen_harness.psi.bootstrap import build_runtime
from hellen_harness.psi.contracts.alpha import RoleSpec

Running = tuple[int, Session]


@pytest.fixture()
def running(tmp_path: Path) -> Iterator[Running]:
    runtime = asyncio.run(build_runtime(tmp_path / "ledger", tmp_path / "model"))
    asyncio.run(runtime.put_role(RoleSpec(id="role-dev", model="echo")))
    session = asyncio.run(runtime.create_session("role-dev", cwd="/work"))
    server = serve(runtime, port=0)
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    try:
        yield server.server_address[1], session
    finally:
        server.shutdown()
        server.server_close()
        thread.join(timeout=5)


def get(
    port: int,
    path: str,
    *,
    header: bool = True,
    token: str | None = None,
) -> tuple[int, dict[str, str], bytes]:
    headers = {"X-Agent-Api": "1"} if header else {}
    if token is not None:
        headers["Authorization"] = f"Bearer {token}"
    try:
        with urlopen(  # noqa: S310
            Request(f"http://127.0.0.1:{port}{path}", headers=headers), timeout=5
        ) as response:
            return response.status, dict(response.headers), response.read()
    except HTTPError as error:
        return error.code, dict(error.headers), error.read()


def test_server_routes(running: Running) -> None:
    port, session = running
    status, headers, body = get(port, "/api/v1/agent/sessions")
    assert status == 200
    assert headers["X-Agent-Api"] == "1"
    assert json.loads(body)["sessions"][0]["id"] == str(session.id)

    request = Request(
        f"http://127.0.0.1:{port}/api/v1/agent/sessions",
        data=json.dumps({"role": "role-dev", "cwd": "/work"}).encode(),
        headers={"X-Agent-Api": "1", "Content-Type": "application/json"},
        method="POST",
    )
    with urlopen(request, timeout=5) as response:  # noqa: S310
        created = json.load(response)
    assert created["session"]["cwd"] == "/work"

    request = Request(
        f"http://127.0.0.1:{port}/api/v1/agent/sessions/{session.id}/messages",
        data=json.dumps({"text": "hello"}).encode(),
        headers={"X-Agent-Api": "1", "Content-Type": "application/json"},
        method="POST",
    )
    with urlopen(request, timeout=5) as response:  # noqa: S310
        payload = json.load(response)
    assert payload["agent"]["text"] == "echo: hello"

    status, _, body = get(port, "/api/v1/agent/sessions", header=False)
    assert status == 400
    assert json.loads(body)["error"]["code"] == "api_version"

    status, _, body = get(port, "/api/v1/agent/missing")
    assert status == 404


def test_stream_endpoint(tmp_path: Path) -> None:
    runtime = asyncio.run(build_runtime(tmp_path / "ledger", tmp_path / "model"))
    asyncio.run(runtime.put_role(RoleSpec(id="role-dev", model="echo")))
    session = asyncio.run(runtime.create_session("role-dev", cwd="/work"))
    server = serve(runtime, port=0)
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    port = server.server_address[1]
    try:
        connection = HTTPConnection("127.0.0.1", port, timeout=5)
        try:
            connection.request(
                "POST",
                f"/api/v1/agent/sessions/{session.id}/messages/stream",
                body=json.dumps({"text": "hello"}),
                headers={"Content-Type": "application/json", "X-Agent-Api": "1"},
            )
            response = connection.getresponse()
            assert response.status == 200
            content_type = response.getheader("Content-Type") or ""
            assert content_type.startswith("text/event-stream")
            body = response.read().decode()
        finally:
            connection.close()
        lines = [line for line in body.splitlines() if line.startswith("data: ")]
        assert len(lines) >= 3
        assert '"type": "user"' in lines[0]
        assert '"type": "done"' in lines[-1]
    finally:
        server.shutdown()
        server.server_close()
        thread.join(timeout=5)


def test_auth_and_rate_limit(tmp_path: Path) -> None:
    runtime = asyncio.run(build_runtime(tmp_path / "ledger", tmp_path / "model"))
    server = serve(runtime, port=0, token="secret", rate_limit=2)
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    port = server.server_address[1]
    try:
        assert get(port, "/api/v1/agent/sessions")[0] == 401
        assert get(port, "/api/v1/agent/health", token=None)[0] == 200
        assert get(port, "/api/v1/agent/sessions", token="secret")[0] == 200
        assert get(port, "/api/v1/agent/sessions", token="secret")[0] == 429
    finally:
        server.shutdown()
        server.server_close()
        thread.join(timeout=5)


def test_non_loopback_without_token_is_rejected(tmp_path: Path) -> None:
    runtime = asyncio.run(build_runtime(tmp_path / "ledger", tmp_path / "model"))
    with pytest.raises(ValueError, match="non-loopback"):
        serve(runtime, host="0.0.0.0", port=0, token=None)
