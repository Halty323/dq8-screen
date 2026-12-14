"""Talking to the server, and keeping the volunteer's identity and input cache.

Standard-library HTTP so that a volunteer can run the client with nothing
installed but numpy. Inputs are cached by content hash and verified on arrival:
a client never runs bytes whose hash it has not checked against the payload
digest it was leased.
"""

from __future__ import annotations

import json
import platform
import threading
import urllib.error
import urllib.request
from pathlib import Path

from .. import __version__
from ..protocol import UNIT_KINDS, payload_digest, sha256_bytes


class ClientError(RuntimeError):
    pass


def default_state_dir() -> Path:
    """Where the client keeps its identity and cache, per platform."""
    import os
    if os.name == "nt":
        base = Path(os.environ.get("LOCALAPPDATA",
                                   Path.home() / "AppData/Local"))
    elif platform.system() == "Darwin":
        base = Path.home() / "Library/Application Support"
    else:
        base = Path(os.environ.get("XDG_DATA_HOME", Path.home() / ".local/share"))
    return base / "dq8net"


class Client:
    def __init__(self, server: str, state_dir: Path | None = None,
                 name: str | None = None, timeout: float = 60.0):
        self.server = server.rstrip("/")
        self.state_dir = Path(state_dir or default_state_dir())
        self.cache = self.state_dir / "inputs"
        self.cache.mkdir(parents=True, exist_ok=True)
        self.identity_path = self.state_dir / "identity.json"
        self.timeout = timeout
        self.name = name
        # Registration is serialised across the client's worker threads. Found
        # by running two threads against a server whose database had been
        # rebuilt: both got 401, both registered, and the second overwrote the
        # first's token while it was holding a lease.
        self._identity_lock = threading.Lock()
        self.worker_id: str | None = None
        self.token: str | None = None

    # ------------------------------------------------------------- plumbing

    def _request(self, method: str, path: str, body: bytes | None = None,
                 ctype: str = "application/json") -> bytes:
        req = urllib.request.Request(self.server + path, data=body,
                                     method=method)
        if body is not None:
            req.add_header("Content-Type", ctype)
        try:
            with urllib.request.urlopen(req, timeout=self.timeout) as resp:
                return resp.read()
        except urllib.error.HTTPError as exc:
            detail = exc.read().decode(errors="replace")[:400]
            try:
                detail = json.loads(detail).get("error", detail)
            except Exception:
                pass
            raise ClientError(f"{method} {path}: HTTP {exc.code}: {detail}"
                              ) from exc
        except urllib.error.URLError as exc:
            raise ClientError(f"{method} {path}: cannot reach "
                              f"{self.server}: {exc.reason}") from exc

    def get(self, path: str) -> dict:
        return json.loads(self._request("GET", path))

    def post(self, path: str, obj: dict) -> dict:
        return json.loads(self._request("POST", path, json.dumps(obj).encode()))

    # ------------------------------------------------------------- identity

    def load_or_register(self) -> dict:
        """One identity per machine, reused across runs so credit accumulates."""
        with self._identity_lock:
            return self._load_or_register()

    def _load_or_register(self) -> dict:
        if self.identity_path.is_file():
            ident = json.loads(self.identity_path.read_text())
            if ident.get("server") == self.server:
                self.worker_id, self.token = ident["worker_id"], ident["token"]
                return ident
        ident = self.post("/api/v1/workers/register", {
            "name": self.name or platform.node() or "volunteer",
            "platform": f"{platform.system()} {platform.machine()} "
                        f"python{platform.python_version()}",
            "client_version": __version__,
            "capabilities": sorted(UNIT_KINDS),
        })
        ident["server"] = self.server
        self.identity_path.parent.mkdir(parents=True, exist_ok=True)
        self.identity_path.write_text(json.dumps(ident, indent=2))
        self.identity_path.chmod(0o600)
        self.worker_id, self.token = ident["worker_id"], ident["token"]
        return ident

    def forget_identity(self) -> None:
        """Used after a quarantine, when a fresh id is the only way back."""
        self.identity_path.unlink(missing_ok=True)
        self.worker_id = self.token = None

    def _auth(self, extra: dict) -> dict:
        if not self.worker_id:
            raise ClientError("not registered")
        return {"worker_id": self.worker_id, "token": self.token, **extra}

    def _post_as_worker(self, path: str, body: dict) -> dict:
        """A worker call that recovers from an identity the server has lost.

        A server rebuilt from an empty database does not know this machine any
        more. Without this the client logs 'unknown worker' for ever; with it,
        it registers again and carries on. A quarantine is a 403 and is left
        alone: that one is meant to stop the client.
        """
        try:
            return self.post(path, self._auth(body))
        except ClientError as exc:
            if "HTTP 401" not in str(exc):
                raise
            stale = self.worker_id
            with self._identity_lock:
                if self.worker_id == stale:
                    self.identity_path.unlink(missing_ok=True)
                    self.worker_id = self.token = None
                    self._load_or_register()
            return self.post(path, self._auth(body))

    # ----------------------------------------------------------------- work

    def lease(self, max_units: int = 1, campaign_id: str | None = None) -> dict:
        body = {"max_units": max_units}
        if campaign_id:
            body["campaign_id"] = campaign_id
        return self._post_as_worker("/api/v1/work/lease", body)

    def submit(self, lease_id: str, result: dict, wall_seconds: float) -> dict:
        # Not retried through _post_as_worker: a new identity cannot own the
        # old identity's lease, so re-registering here would turn a lost reply
        # into a confusing 404.
        return self.post("/api/v1/work/submit", self._auth({
            "lease_id": lease_id, "result": result,
            "wall_seconds": round(wall_seconds, 3),
            "client_version": __version__}))

    def abandon(self, lease_id: str, reason: str = "") -> dict:
        return self.post("/api/v1/work/abandon", self._auth(
            {"lease_id": lease_id, "reason": reason[:300]}))

    # --------------------------------------------------------------- inputs

    def fetch_inputs(self, unit: dict) -> dict[str, Path]:
        """Download what a unit needs, verify the hashes, verify the payload.

        The payload digest is recomputed from the kind, the parameters and the
        hashes of the files actually on disk. If the server sent a payload that
        does not hash to the digest it leased, the client runs nothing: that is
        the one check that makes 'the client contains no science' safe, because
        it means the client can only ever run the computation that was
        published.
        """
        paths: dict[str, Path] = {}
        for item in unit.get("inputs", []):
            digest, name = item["sha256"], item["name"]
            path = self.cache / digest[:2] / digest
            if path.is_file() and sha256_bytes(path.read_bytes()) == digest:
                paths[name] = path
                continue
            data = self._request("GET", f"/api/v1/inputs/{digest}")
            got = sha256_bytes(data)
            if got != digest:
                raise ClientError(
                    f"input {name} does not match its hash: asked for "
                    f"{digest[:12]}, got {got[:12]}")
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_bytes(data)
            paths[name] = path
        want = payload_digest(unit["kind"], unit["payload"],
                              unit.get("inputs", []))
        if want != unit.get("payload_sha256"):
            raise ClientError(
                "payload hash mismatch: the server leased "
                f"{str(unit.get('payload_sha256'))[:12]} but the payload and "
                f"inputs hash to {want[:12]}. Refusing to run it.")
        return paths

    def cache_size(self) -> int:
        return sum(p.stat().st_size for p in self.cache.rglob("*")
                   if p.is_file())
