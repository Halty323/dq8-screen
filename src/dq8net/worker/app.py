"""The desktop app: a local control panel the volunteer opens in their browser.

Why a browser window and not a native toolkit. The three desktops have to be
supported from one codebase by one person, Tk looks like 1998 and bundling a
browser engine is a 100 MB download for a status panel. This serves a page on
127.0.0.1 that only this machine can reach, which is how Transmission, qBittorrent
and Syncthing solve the same problem.
"""

from __future__ import annotations

import json
import mimetypes
import threading
import time
from http.server import BaseHTTPRequestHandler
from pathlib import Path
from urllib.parse import parse_qs, urlparse

from ..netutil import DISCONNECTED, TolerantHTTPServer
from .client import ClientError
from .engine import Engine

WEB = Path(__file__).parent / "web"


class _NetworkCache:
    """The public numbers, fetched rarely: the panel refreshes every second and
    the server should not see one request per volunteer per second for them."""

    def __init__(self, engine: Engine, ttl: float = 10.0):
        self.engine, self.ttl = engine, ttl
        self.at, self.value = 0.0, {"error": "not fetched yet"}

    def get(self) -> dict:
        if time.time() - self.at < self.ttl:
            return self.value
        try:
            stats = self.engine.client.get("/api/v1/stats")
            camps = self.engine.client.get("/api/v1/campaigns")
            board = self.engine.client.get("/api/v1/leaderboard?limit=10")
            self.value = {**stats, "campaigns_detail": camps["campaigns"],
                          "leaderboard": board["workers"]}
        except ClientError as exc:
            self.value = {"error": str(exc)}
        self.at = time.time()
        return self.value


def make_handler(engine: Engine, network: _NetworkCache, token: str):
    class Handler(BaseHTTPRequestHandler):
        server_version = "dq8net-app/0.1"
        protocol_version = "HTTP/1.1"

        def log_message(self, fmt, *args):  # noqa: A003
            pass  # the panel's own requests are noise

        def _send(self, status: int, ctype: str, body: bytes) -> bool:
            """Write a response, and shrug if the client has already gone.

            A browser closing a tab, reloading, or giving up on a slow request
            leaves this socket dead, and writing to it raises. That is a normal
            event in a panel that polls every second, not a fault, and a
            volunteer should not see a stack trace because they closed a
            window. Returns whether the response actually went out.
            """
            try:
                self.send_response(status)
                self.send_header("Content-Type", ctype)
                self.send_header("Content-Length", str(len(body)))
                self.end_headers()
                if self.command != "HEAD":
                    self.wfile.write(body)
                return True
            except DISCONNECTED:
                self.close_connection = True
                return False

        def _json(self, obj, status: int = 200) -> bool:
            return self._send(status, "application/json; charset=utf-8",
                              json.dumps(obj, default=float).encode())

        def _authorised(self, query: dict) -> bool:
            """A single-user panel still needs a token: anything running on
            this machine can reach 127.0.0.1, including a web page."""
            given = (query.get("t", [""])[0]
                     or self.headers.get("X-Panel-Token", ""))
            return given == token

        def do_GET(self):  # noqa: N802
            url = urlparse(self.path)
            query = parse_qs(url.query)
            if url.path == "/api/state":
                if not self._authorised(query):
                    return self._json({"error": "bad panel token"}, 403)
                return self._json({"worker": engine.snapshot(),
                                   "network": network.get()})
            if url.path.startswith("/api/"):
                return self._json({"error": "unknown endpoint"}, 404)
            rel = url.path.lstrip("/") or "index.html"
            target = (WEB / rel).resolve()
            try:
                target.relative_to(WEB.resolve())
            except ValueError:
                return self._send(403, "text/plain", b"no")
            if not target.is_file():
                target = WEB / "index.html"
            ctype = mimetypes.guess_type(str(target))[0] or "text/plain"
            body = target.read_bytes()
            if target.name == "index.html":
                body = body.replace(b"__PANEL_TOKEN__", token.encode())
            self._send(200, ctype, body)

        def do_POST(self):  # noqa: N802
            url = urlparse(self.path)
            # Read the body whatever happens next: leaving it unread on a
            # keep-alive connection makes the next request on it unparseable.
            length = int(self.headers.get("Content-Length") or 0)
            raw = self.rfile.read(length) if length else b""
            if not self._authorised(parse_qs(url.query)):
                return self._json({"error": "bad panel token"}, 403)
            try:
                body = json.loads(raw or b"{}")
            except json.JSONDecodeError as exc:
                return self._json({"error": f"body is not JSON: {exc}"}, 400)
            actions = {
                "/api/start": lambda: engine.start(),
                "/api/pause": lambda: engine.pause(),
                "/api/resume": lambda: engine.resume(),
                "/api/stop": lambda: engine.stop(),
                "/api/threads": lambda: engine.set_threads(body.get("threads", 1)),
            }
            fn = actions.get(url.path)
            if not fn:
                return self._json({"error": "unknown action"}, 404)
            try:
                return self._json(fn())
            except DISCONNECTED:
                self.close_connection = True
                return None
            except Exception as exc:  # noqa: BLE001
                # Reporting the failure must not be able to fail: the original
                # traceback was pointless, and a second one from the error path
                # was what turned one closed tab into two stack traces.
                return self._json({"error": f"{type(exc).__name__}: {exc}"}, 500)

    return Handler


def serve_panel(engine: Engine, host: str = "127.0.0.1", port: int = 8765,
                token: str = "local"
                ) -> tuple[TolerantHTTPServer, threading.Thread, str]:
    httpd = TolerantHTTPServer((host, port),
                               make_handler(engine, _NetworkCache(engine),
                                            token))
    thread = threading.Thread(target=httpd.serve_forever, daemon=True,
                              name="dq8net-panel")
    thread.start()
    return httpd, thread, f"http://{host}:{httpd.server_port}/?t={token}"
