"""HTTP glue: routes under /api/v1, the dashboard everywhere else."""

from __future__ import annotations

import mimetypes
import threading
from http.server import BaseHTTPRequestHandler
from pathlib import Path
from urllib.parse import parse_qs, urlparse

from ..netutil import DISCONNECTED, TolerantHTTPServer
from .api import Api

WEB = Path(__file__).parent / "web"


def make_handler(api: Api, web_root: Path = WEB, quiet: bool = False):
    class Handler(BaseHTTPRequestHandler):
        server_version = "dq8net/0.1"
        protocol_version = "HTTP/1.1"

        def log_message(self, fmt, *args):  # noqa: A003
            if not quiet:
                super().log_message(fmt, *args)

        # ---------------------------------------------------------- helpers

        def _headers(self) -> dict:
            return {k.lower(): v for k, v in self.headers.items()}

        def _send(self, status: int, headers: dict, body: bytes) -> bool:
            """Write a response, and shrug if the client has already gone.

            The dashboard polls; a closed tab leaves a dead socket behind. The
            work itself is already recorded by the time anything is written
            back, so a failed write costs nothing but must not print a trace.
            """
            try:
                self.send_response(status)
                for k, v in headers.items():
                    self.send_header(k, v)
                self.send_header("Content-Length", str(len(body)))
                # The dashboard may be served from somewhere other than the API.
                self.send_header("Access-Control-Allow-Origin", "*")
                self.send_header("Access-Control-Allow-Headers",
                                 "Content-Type, Authorization, X-Worker-Id")
                self.end_headers()
                if self.command != "HEAD":
                    self.wfile.write(body)
                return True
            except DISCONNECTED:
                self.close_connection = True
                return False

        def _read_body(self) -> bytes:
            length = int(self.headers.get("Content-Length") or 0)
            return self.rfile.read(length) if length else b""

        def _serve_static(self, path: str) -> None:
            rel = path.lstrip("/") or "index.html"
            target = (web_root / rel).resolve()
            try:
                target.relative_to(web_root.resolve())
            except ValueError:
                self._send(403, {"Content-Type": "text/plain"}, b"no")
                return
            if target.is_dir():
                target = target / "index.html"
            if not target.is_file():
                # Single-page app: unknown paths get the shell.
                target = web_root / "index.html"
                if not target.is_file():
                    self._send(404, {"Content-Type": "text/plain"},
                               b"not found")
                    return
            ctype = mimetypes.guess_type(str(target))[0] or "text/plain"
            self._send(200, {"Content-Type": ctype,
                             "Cache-Control": "no-cache"},
                       target.read_bytes())

        # ----------------------------------------------------------- verbs

        def _handle(self, method: str) -> None:
            url = urlparse(self.path)
            if url.path.startswith("/api/"):
                status, headers, body = api.dispatch(
                    method, url.path, parse_qs(url.query), self._read_body(),
                    self._headers())
                self._send(status, headers, body)
            elif method in ("GET", "HEAD"):
                self._serve_static(url.path)
            else:
                self._send(404, {"Content-Type": "text/plain"}, b"not found")

        def do_GET(self):  # noqa: N802
            self._handle("GET")

        def do_HEAD(self):  # noqa: N802
            self._handle("HEAD")

        def do_POST(self):  # noqa: N802
            self._handle("POST")

        def do_OPTIONS(self):  # noqa: N802
            self._send(204, {}, b"")

    return Handler


def serve(api: Api, host: str = "0.0.0.0", port: int = 8080,
          web_root: Path = WEB, quiet: bool = False
          ) -> tuple[TolerantHTTPServer, threading.Thread]:
    """Start the server in a background thread and return it."""
    httpd = TolerantHTTPServer((host, port),
                               make_handler(api, web_root, quiet))
    thread = threading.Thread(target=httpd.serve_forever, daemon=True,
                              name="dq8net-server")
    thread.start()
    return httpd, thread
