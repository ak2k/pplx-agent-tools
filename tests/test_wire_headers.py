"""The request headers `Client` puts on the wire, captured on loopback.

curl_cffi's impersonation adds headers below the session's own, so the session's
header dict does not show what is sent.
"""

from __future__ import annotations

import threading
from collections.abc import Callable, Iterator
from email.message import Message
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

import pytest

from pplx_agent_tools.wire import RECONNECT_PATH, Client

THREAD = "11111111-2222-3333-4444-555555555555"
FETCH_METADATA = {
    "sec-fetch-dest": ["empty"],
    "sec-fetch-mode": ["cors"],
    "sec-fetch-site": ["same-origin"],
}

Captured = list[tuple[str, str, Message]]


@pytest.fixture
def capture_server() -> Iterator[tuple[str, Captured]]:
    captured: Captured = []

    class _Handler(BaseHTTPRequestHandler):
        def _answer(self) -> None:
            self.rfile.read(int(self.headers.get("content-length", 0)))
            captured.append((self.command, self.path, self.headers))
            sse = self.path.startswith("/rest/sse/")
            body = b"data: {}\n\n" if sse else b"{}"
            self.send_response(200)
            self.send_header("content-type", "text/event-stream" if sse else "application/json")
            self.send_header("content-length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)

        do_GET = do_POST = do_DELETE = _answer

        def log_message(self, format: str, *args: object) -> None:
            pass

    try:
        srv = ThreadingHTTPServer(("127.0.0.1", 0), _Handler)
    except OSError as e:
        pytest.skip(f"loopback unavailable: {e}")
    srv.daemon_threads = True
    threading.Thread(target=srv.serve_forever, daemon=True).start()
    try:
        yield f"http://127.0.0.1:{srv.server_port}", captured
    finally:
        srv.shutdown()
        srv.server_close()


# curl_cffi silences its own warnings, which pytest turns back on.
@pytest.mark.filterwarnings("ignore::curl_cffi.utils.CurlCffiWarning")
@pytest.mark.parametrize("user_agent", [None, "Mozilla/5.0 profile"])
@pytest.mark.parametrize(
    ("method", "path", "call"),
    [
        pytest.param("GET", "/rest/x", lambda c: c.get_json("/rest/x"), id="get"),
        pytest.param("POST", "/rest/x", lambda c: c.post_json("/rest/x", {}), id="post"),
        pytest.param(
            "POST", "/rest/sse/x", lambda c: list(c.sse_post("/rest/sse/x", {})), id="sse-post"
        ),
        pytest.param(
            "POST", RECONNECT_PATH + THREAD, lambda c: list(c.sse_reconnect(THREAD)), id="reconnect"
        ),
        pytest.param(
            "DELETE",
            "/rest/thread/delete_thread_by_entry_uuid",
            lambda c: c.delete_thread(THREAD, "token"),
            id="delete",
        ),
        pytest.param(
            "POST",
            "/rest/sse/perplexity_terminate",
            lambda c: c.terminate(THREAD, THREAD, "model"),
            id="terminate",
        ),
    ],
)
def test_every_request_carries_a_page_scripts_fetch_metadata(
    capture_server: tuple[str, Captured],
    method: str,
    path: str,
    call: Callable[[Client], object],
    user_agent: str | None,
) -> None:
    base_url, captured = capture_server
    call(Client({"a": "b"}, base_url=base_url, user_agent=user_agent))

    [(sent_method, sent_path, headers)] = captured
    assert (sent_method, sent_path.partition("?")[0]) == (method, path)
    fetch_metadata = {n.lower() for n in headers if n.lower().startswith("sec-fetch-")}
    assert {name: headers.get_all(name) for name in fetch_metadata} == FETCH_METADATA
    assert "upgrade-insecure-requests" not in headers
    [sent_user_agent] = headers.get_all("user-agent", [])
    if user_agent:
        assert sent_user_agent == user_agent
    else:
        assert "Chrome/" in sent_user_agent
