"""HTTP in front of the store: a small router, JSON bodies, two kinds of auth.

Public read endpoints need nothing, so the dashboard is a static page against a
plain API. Work endpoints need a worker id and token. Admin endpoints need the
admin token, which the server prints once at start-up and which a script passes
as a bearer token.
"""

from __future__ import annotations

import json
import re
from typing import Any, Callable

from .. import protocol as P
from .store import ServerError, Store

Handler = Callable[..., Any]

MAX_BODY = 8 * 1024 * 1024


class Api:
    def __init__(self, store: Store, admin_token: str):
        self.store = store
        self.admin_token = admin_token
        self.routes: list[tuple[str, re.Pattern, Handler]] = []
        self._wire()

    def route(self, method: str, pattern: str, fn: Handler) -> None:
        self.routes.append((method, re.compile("^" + pattern + "$"), fn))

    def _wire(self) -> None:
        r = self.route
        r("GET", r"/api/v1/health", self.health)
        r("GET", r"/api/v1/stats", self.stats)
        r("GET", r"/api/v1/campaigns", self.campaigns)
        r("GET", r"/api/v1/campaigns/([^/]+)", self.campaign)
        r("GET", r"/api/v1/campaigns/([^/]+)/results", self.results)
        r("GET", r"/api/v1/leaderboard", self.leaderboard)
        r("GET", r"/api/v1/events", self.events)
        r("GET", r"/api/v1/inputs/([0-9a-f]{64})", self.input_file)

        r("POST", r"/api/v1/workers/register", self.register_worker)
        r("POST", r"/api/v1/work/lease", self.lease)
        r("POST", r"/api/v1/work/submit", self.submit)
        r("POST", r"/api/v1/work/abandon", self.abandon)

        r("POST", r"/api/v1/admin/campaigns", self.admin_register_campaign)
        r("POST", r"/api/v1/admin/campaigns/([^/]+)/units", self.admin_add_units)
        r("POST", r"/api/v1/admin/campaigns/([^/]+)/state", self.admin_state)
        r("POST", r"/api/v1/admin/inputs", self.admin_put_input)

    # --------------------------------------------------------- dispatching

    def dispatch(self, method: str, path: str, query: dict,
                 body: bytes, headers: dict) -> tuple[int, dict, bytes]:
        for m, pattern, fn in self.routes:
            match = pattern.match(path)
            if not match:
                continue
            if m != method:
                return self._json(405, {"error": f"{path} takes {m}"})
            try:
                with self.store.lock:
                    out = fn(*match.groups(), query=query, body=body,
                             headers=headers)
            except ServerError as exc:
                return self._json(exc.status, {"error": str(exc)})
            except P.ProtocolError as exc:
                return self._json(400, {"error": str(exc)})
            except (ValueError, KeyError, TypeError) as exc:
                return self._json(400, {"error": f"{type(exc).__name__}: {exc}"})
            if isinstance(out, tuple):
                status, payload, ctype = out
                return status, {"Content-Type": ctype}, payload
            return self._json(200, out)
        return self._json(404, {"error": f"no route for {method} {path}"})

    @staticmethod
    def _json(status: int, obj: Any) -> tuple[int, dict, bytes]:
        data = json.dumps(obj, indent=2, default=float).encode()
        return status, {"Content-Type": "application/json; charset=utf-8"}, data

    @staticmethod
    def _body(body: bytes) -> dict:
        if not body:
            return {}
        if len(body) > MAX_BODY:
            raise ServerError("request body too large", 413)
        try:
            obj = json.loads(body)
        except json.JSONDecodeError as exc:
            raise ServerError(f"body is not JSON: {exc}") from exc
        if not isinstance(obj, dict):
            raise ServerError("body must be a JSON object")
        return obj

    def _worker(self, body: dict, headers: dict):
        wid = body.get("worker_id") or headers.get("x-worker-id", "")
        token = body.get("token") or ""
        if not token:
            auth = headers.get("authorization", "")
            if auth.lower().startswith("bearer "):
                token = auth[7:]
        if not wid:
            raise ServerError("worker_id is required", 401)
        return self.store.authenticate(wid, token)

    def _admin(self, headers: dict) -> None:
        auth = headers.get("authorization", "")
        token = auth[7:] if auth.lower().startswith("bearer ") else ""
        import secrets as _s
        if not token or not _s.compare_digest(token, self.admin_token):
            raise ServerError("admin token required", 401)

    # -------------------------------------------------------------- public

    def health(self, **kw):
        return {"ok": True, "protocol": P.PROTOCOL_VERSION,
                "kinds": P.UNIT_KINDS}

    def stats(self, **kw):
        return self.store.stats()

    def campaigns(self, **kw):
        return {"campaigns": self.store.campaigns()}

    def campaign(self, cid, **kw):
        return self.store.campaign_view(cid)

    def results(self, cid, *, query, **kw):
        limit = int(query.get("limit", ["200"])[0])
        only_done = query.get("all", ["0"])[0] not in ("1", "true")
        return {"campaign_id": cid,
                "results": self.store.results_view(cid, limit, only_done)}

    def leaderboard(self, *, query, **kw):
        return {"workers": self.store.leaderboard(
            int(query.get("limit", ["25"])[0]))}

    def events(self, *, query, **kw):
        return {"events": self.store.recent_events(
            int(query.get("limit", ["50"])[0]))}

    def input_file(self, digest, **kw):
        row = self.store.get_input(digest)
        return 200, bytes(row["bytes"]), row["media_type"]

    # ---------------------------------------------------------------- work

    def register_worker(self, *, body, **kw):
        b = self._body(body)
        return self.store.register_worker(
            name=str(b.get("name", ""))[:80],
            platform=str(b.get("platform", ""))[:80],
            client_version=str(b.get("client_version", ""))[:40],
            capabilities=list(b.get("capabilities") or []))

    def lease(self, *, body, headers, **kw):
        b = self._body(body)
        worker = self._worker(b, headers)
        units = self.store.lease(worker, int(b.get("max_units", 1)),
                                 b.get("campaign_id"))
        out = {"units": units, "backoff_seconds": 30 if not units else 0}
        if not units:
            # Say which kind of empty this is. "No work queued" while the
            # dashboard shows units waiting reads as a contradiction, and the
            # usual reason is that the only units left are ones this machine
            # has already answered and must not answer twice.
            held = self.store.awaiting_replica(b.get("campaign_id"))
            out["idle_reason"] = (
                f"{held} unit(s) are answered once and are waiting for a "
                "second, different volunteer. This machine cannot check its "
                "own answer." if held else "no work queued")
            out["awaiting_replica"] = held
        return out

    def submit(self, *, body, headers, **kw):
        b = self._body(body)
        worker = self._worker(b, headers)
        for field in ("lease_id", "result"):
            if field not in b:
                raise ServerError(f"submit needs '{field}'")
        return self.store.submit(worker, str(b["lease_id"]), b["result"],
                                 float(b.get("wall_seconds") or 0.0),
                                 str(b.get("client_version", "")))

    def abandon(self, *, body, headers, **kw):
        b = self._body(body)
        worker = self._worker(b, headers)
        return self.store.abandon(worker, str(b.get("lease_id", "")),
                                  str(b.get("reason", "")))

    # --------------------------------------------------------------- admin

    def admin_register_campaign(self, *, body, headers, **kw):
        self._admin(headers)
        b = self._body(body)
        definition = b.get("definition") or b
        out = self.store.register_campaign(definition)
        units = definition.get("units") or []
        if units and out["created"]:
            out.update(self.store.add_units(out["campaign_id"], units))
        return out

    def admin_add_units(self, cid, *, body, headers, **kw):
        self._admin(headers)
        b = self._body(body)
        return self.store.add_units(cid, b.get("units") or [])

    def admin_state(self, cid, *, body, headers, **kw):
        self._admin(headers)
        b = self._body(body)
        self.store.set_campaign_state(cid, str(b.get("state", "")))
        return {"campaign_id": cid, "state": b.get("state")}

    def admin_put_input(self, *, body, headers, query, **kw):
        """Raw bytes in, content hash out. The name is a query parameter so the
        body stays exactly the file."""
        self._admin(headers)
        name = query.get("name", ["input"])[0]
        media = query.get("media_type", ["application/octet-stream"])[0]
        digest = self.store.put_input(name, body, media)
        return {"sha256": digest, "name": name, "bytes": len(body)}
