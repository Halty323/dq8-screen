"""Everything the server knows, in one SQLite file.

Design notes that are decisions, not taste:

  * Work units are leased with a deadline, not tracked with a heartbeat. A
    volunteer machine is switched off mid-unit as a matter of course; a
    deadline that simply expires and reissues needs no liveness protocol.
  * Submitting is idempotent on the lease. A client that submits, loses the
    reply and retries must not be counted twice, and must not be told it did
    something wrong.
  * Redundancy is sampled, not universal. Doubling every unit halves the
    throughput of the whole network to catch a rare liar; a sampled fraction
    plus spiked known-answer units catches the same liar for a few per cent.
  * A spiked unit is indistinguishable from real work to the client. Its
    expected answer never leaves the server.
"""

from __future__ import annotations

import hashlib
import json
import os
import secrets
import sqlite3
import threading
import time
from pathlib import Path
from typing import Any, Iterable

from .. import protocol as P

SCHEMA_VERSION = 1

SCHEMA = """
CREATE TABLE IF NOT EXISTS meta (
    key TEXT PRIMARY KEY, value TEXT NOT NULL);

CREATE TABLE IF NOT EXISTS campaigns (
    id                  TEXT PRIMARY KEY,
    name                TEXT NOT NULL,
    kind                TEXT NOT NULL,
    question            TEXT NOT NULL DEFAULT '',
    definition_sha256   TEXT NOT NULL,
    definition          TEXT NOT NULL,
    state               TEXT NOT NULL DEFAULT 'open',
    credit_per_unit     REAL NOT NULL DEFAULT 1.0,
    lease_seconds       INTEGER NOT NULL DEFAULT 3600,
    replication_fraction REAL NOT NULL DEFAULT 0.1,
    quorum              INTEGER NOT NULL DEFAULT 2,
    spike_fraction      REAL NOT NULL DEFAULT 0.05,
    tolerance           TEXT NOT NULL DEFAULT '{}',
    created_at          REAL NOT NULL);

CREATE TABLE IF NOT EXISTS inputs (
    sha256      TEXT PRIMARY KEY,
    name        TEXT NOT NULL,
    media_type  TEXT NOT NULL DEFAULT 'application/octet-stream',
    bytes       BLOB NOT NULL,
    created_at  REAL NOT NULL);

CREATE TABLE IF NOT EXISTS units (
    id              INTEGER PRIMARY KEY AUTOINCREMENT,
    campaign_id     TEXT NOT NULL REFERENCES campaigns(id),
    seq             INTEGER NOT NULL,
    kind            TEXT NOT NULL,
    label           TEXT NOT NULL DEFAULT '',
    payload         TEXT NOT NULL,
    inputs          TEXT NOT NULL,
    payload_sha256  TEXT NOT NULL,
    state           TEXT NOT NULL DEFAULT 'ready',
    replicas_wanted INTEGER NOT NULL DEFAULT 1,
    spike           INTEGER NOT NULL DEFAULT 0,
    expected        TEXT,
    consensus       TEXT,
    created_at      REAL NOT NULL,
    finished_at     REAL,
    UNIQUE (campaign_id, seq));
CREATE INDEX IF NOT EXISTS units_ready ON units(state, campaign_id);

CREATE TABLE IF NOT EXISTS workers (
    id              TEXT PRIMARY KEY,
    token_sha256    TEXT NOT NULL,
    name            TEXT NOT NULL,
    platform        TEXT NOT NULL DEFAULT '',
    client_version  TEXT NOT NULL DEFAULT '',
    capabilities    TEXT NOT NULL DEFAULT '[]',
    state           TEXT NOT NULL DEFAULT 'active',
    units_done      INTEGER NOT NULL DEFAULT 0,
    credit          REAL NOT NULL DEFAULT 0.0,
    seconds_donated REAL NOT NULL DEFAULT 0.0,
    spikes_passed   INTEGER NOT NULL DEFAULT 0,
    spikes_failed   INTEGER NOT NULL DEFAULT 0,
    divergences     INTEGER NOT NULL DEFAULT 0,
    created_at      REAL NOT NULL,
    last_seen       REAL NOT NULL);

CREATE TABLE IF NOT EXISTS leases (
    id          TEXT PRIMARY KEY,
    unit_id     INTEGER NOT NULL REFERENCES units(id),
    worker_id   TEXT NOT NULL REFERENCES workers(id),
    state       TEXT NOT NULL DEFAULT 'open',
    issued_at   REAL NOT NULL,
    expires_at  REAL NOT NULL);
CREATE INDEX IF NOT EXISTS leases_open ON leases(state, expires_at);
CREATE INDEX IF NOT EXISTS leases_unit ON leases(unit_id);

CREATE TABLE IF NOT EXISTS results (
    id              INTEGER PRIMARY KEY AUTOINCREMENT,
    unit_id         INTEGER NOT NULL REFERENCES units(id),
    worker_id       TEXT NOT NULL REFERENCES workers(id),
    lease_id        TEXT NOT NULL UNIQUE REFERENCES leases(id),
    result          TEXT NOT NULL,
    wall_seconds    REAL NOT NULL DEFAULT 0.0,
    client_version  TEXT NOT NULL DEFAULT '',
    status          TEXT NOT NULL DEFAULT 'accepted',
    submitted_at    REAL NOT NULL);
CREATE INDEX IF NOT EXISTS results_unit ON results(unit_id);

CREATE TABLE IF NOT EXISTS events (
    id      INTEGER PRIMARY KEY AUTOINCREMENT,
    at      REAL NOT NULL,
    kind    TEXT NOT NULL,
    detail  TEXT NOT NULL);
CREATE INDEX IF NOT EXISTS events_at ON events(at);
"""


class ServerError(RuntimeError):
    """A request the server refuses, with an HTTP status attached."""

    def __init__(self, message: str, status: int = 400):
        super().__init__(message)
        self.status = status


def _now() -> float:
    return time.time()


def _hash_token(token: str) -> str:
    return hashlib.sha256(token.encode()).hexdigest()


class Store:
    def __init__(self, path: str | Path = "dq8net.sqlite3"):
        self.path = str(path)
        # One writer at a time. Leasing, deciding a unit and reaping expired
        # leases are each several statements that must not interleave, and a
        # volunteer server of this size has no reason to want more concurrency
        # than a single lock allows. The HTTP layer holds it for a request.
        self.lock = threading.RLock()
        new = self.path == ":memory:" or not os.path.exists(self.path)
        self.db = sqlite3.connect(self.path, check_same_thread=False,
                                  isolation_level=None)
        self.db.row_factory = sqlite3.Row
        self.db.execute("PRAGMA journal_mode=WAL")
        self.db.execute("PRAGMA foreign_keys=ON")
        self.db.executescript(SCHEMA)
        if new or not self._meta("schema_version"):
            self._set_meta("schema_version", str(SCHEMA_VERSION))
        got = self._meta("schema_version")
        if got != str(SCHEMA_VERSION):
            raise ServerError(
                f"database {self.path} is schema version {got}, this server "
                f"speaks {SCHEMA_VERSION}", 500)

    # ----------------------------------------------------------- plumbing

    def _meta(self, key: str) -> str | None:
        row = self.db.execute("SELECT value FROM meta WHERE key=?",
                              (key,)).fetchone()
        return row["value"] if row else None

    def _set_meta(self, key: str, value: str) -> None:
        self.db.execute(
            "INSERT INTO meta(key,value) VALUES(?,?) "
            "ON CONFLICT(key) DO UPDATE SET value=excluded.value", (key, value))

    def event(self, _kind: str, /, **detail) -> None:
        self.db.execute("INSERT INTO events(at,kind,detail) VALUES(?,?,?)",
                        (_now(), _kind, P.canonical(detail)))

    def close(self) -> None:
        self.db.close()

    # ---------------------------------------------------------- campaigns

    def register_campaign(self, definition: dict) -> dict:
        """Register a campaign. The definition is hashed into its id.

        Campaigns are append-only, as everywhere else in this project: a
        changed definition is a different campaign, and re-registering the same
        definition is a no-op rather than an error, so a deploy script can be
        run twice.
        """
        for field in ("name", "kind"):
            if field not in definition:
                raise ServerError(f"campaign definition needs '{field}'")
        kind = definition["kind"]
        if kind not in P.UNIT_KINDS:
            raise ServerError(f"unknown unit kind {kind!r}; this server runs "
                              f"{sorted(P.UNIT_KINDS)}")
        spec = {k: v for k, v in definition.items() if k != "units"}
        digest = P.sha256_json(spec)
        cid = f"{definition['name']}-{digest[:12]}"
        row = self.db.execute("SELECT * FROM campaigns WHERE id=?",
                              (cid,)).fetchone()
        if row:
            return {"campaign_id": cid, "created": False,
                    "units": self._unit_count(cid)}
        pol = definition.get("policy", {})
        self.db.execute(
            "INSERT INTO campaigns(id,name,kind,question,definition_sha256,"
            "definition,state,credit_per_unit,lease_seconds,"
            "replication_fraction,quorum,spike_fraction,tolerance,created_at) "
            "VALUES(?,?,?,?,?,?,?,?,?,?,?,?,?,?)",
            (cid, definition["name"], kind, definition.get("question", ""),
             digest, P.canonical(spec), "open",
             float(pol.get("credit_per_unit", 1.0)),
             int(pol.get("lease_seconds", 3600)),
             float(pol.get("replication_fraction", 0.1)),
             int(pol.get("quorum", 2)),
             float(pol.get("spike_fraction", 0.05)),
             P.canonical(pol.get("tolerance", {})), _now()))
        self.event("campaign.registered", campaign_id=cid, kind=kind)
        return {"campaign_id": cid, "created": True, "units": 0}

    def campaign(self, cid: str) -> sqlite3.Row:
        row = self.db.execute("SELECT * FROM campaigns WHERE id=?",
                              (cid,)).fetchone()
        if not row:
            raise ServerError(f"no campaign {cid!r}", 404)
        return row

    def set_campaign_state(self, cid: str, state: str) -> None:
        if state not in ("open", "paused", "closed"):
            raise ServerError(f"bad campaign state {state!r}")
        self.campaign(cid)
        self.db.execute("UPDATE campaigns SET state=? WHERE id=?", (state, cid))
        self.event("campaign.state", campaign_id=cid, state=state)

    def _unit_count(self, cid: str) -> int:
        return self.db.execute("SELECT COUNT(*) c FROM units WHERE campaign_id=?",
                               (cid,)).fetchone()["c"]

    # --------------------------------------------------------- input files

    def put_input(self, name: str, data: bytes,
                  media_type: str = "application/octet-stream") -> str:
        """Store an input file by its content hash and return the hash."""
        digest = P.sha256_bytes(data)
        self.db.execute(
            "INSERT OR IGNORE INTO inputs(sha256,name,media_type,bytes,"
            "created_at) VALUES(?,?,?,?,?)",
            (digest, name, media_type, data, _now()))
        return digest

    def get_input(self, digest: str) -> sqlite3.Row:
        row = self.db.execute("SELECT * FROM inputs WHERE sha256=?",
                              (digest,)).fetchone()
        if not row:
            raise ServerError(f"no input {digest[:12]}", 404)
        return row

    # --------------------------------------------------------------- units

    def add_units(self, cid: str, units: Iterable[dict]) -> dict:
        """Append units to a campaign.

        Each unit is {payload, inputs, label?, spike?, expected?}. `inputs` is a
        list of {name, sha256}, which must already be stored. The payload hash
        the client checks is computed here, once, and never recomputed from a
        mutable row.
        """
        camp = self.campaign(cid)
        if camp["state"] == "closed":
            raise ServerError(f"campaign {cid} is closed", 409)
        seq = self.db.execute(
            "SELECT COALESCE(MAX(seq),-1) m FROM units WHERE campaign_id=?",
            (cid,)).fetchone()["m"]
        added, spikes = 0, 0
        for u in units:
            payload = u.get("payload") or {}
            inputs = u.get("inputs") or []
            for i in inputs:
                self.get_input(i["sha256"])
            seq += 1
            digest = P.payload_digest(camp["kind"], payload, inputs)
            spike = 1 if u.get("spike") else 0
            if spike and not u.get("expected"):
                raise ServerError("a spiked unit needs an expected result")
            replicas = int(u.get("replicas_wanted") or 1)
            self.db.execute(
                "INSERT INTO units(campaign_id,seq,kind,label,payload,inputs,"
                "payload_sha256,state,replicas_wanted,spike,expected,created_at)"
                " VALUES(?,?,?,?,?,?,?,'ready',?,?,?,?)",
                (cid, seq, camp["kind"], str(u.get("label", "")),
                 P.canonical(payload), P.canonical(inputs), digest,
                 replicas, spike,
                 P.canonical(u["expected"]) if spike else None, _now()))
            added += 1
            spikes += spike
        self.event("units.added", campaign_id=cid, added=added, spikes=spikes)
        return {"campaign_id": cid, "added": added, "spiked": spikes,
                "total": self._unit_count(cid)}

    # ------------------------------------------------------------- workers

    def register_worker(self, name: str, platform: str = "",
                        client_version: str = "",
                        capabilities: list[str] | None = None) -> dict:
        wid = "w_" + secrets.token_hex(8)
        token = secrets.token_urlsafe(24)
        caps = [c for c in (capabilities or []) if c in P.UNIT_KINDS]
        self.db.execute(
            "INSERT INTO workers(id,token_sha256,name,platform,client_version,"
            "capabilities,created_at,last_seen) VALUES(?,?,?,?,?,?,?,?)",
            (wid, _hash_token(token), name[:80] or "anonymous", platform[:80],
             client_version[:40], P.canonical(caps), _now(), _now()))
        self.event("worker.registered", worker_id=wid, name=name[:80],
                   platform=platform[:80])
        return {"worker_id": wid, "token": token, "capabilities": caps,
                "server_kinds": P.UNIT_KINDS}

    def authenticate(self, worker_id: str, token: str) -> sqlite3.Row:
        row = self.db.execute("SELECT * FROM workers WHERE id=?",
                              (worker_id,)).fetchone()
        if not row or not secrets.compare_digest(row["token_sha256"],
                                                 _hash_token(token or "")):
            raise ServerError("unknown worker or bad token", 401)
        self.db.execute("UPDATE workers SET last_seen=? WHERE id=?",
                        (_now(), worker_id))
        return row

    # -------------------------------------------------------------- leases

    def reap_expired(self) -> int:
        """Return expired leases to the queue. Cheap, called on every lease."""
        now = _now()
        rows = self.db.execute(
            "SELECT id, unit_id FROM leases WHERE state='open' AND expires_at<?",
            (now,)).fetchall()
        for r in rows:
            self.db.execute("UPDATE leases SET state='expired' WHERE id=?",
                            (r["id"],))
            self._reconsider(r["unit_id"])
        if rows:
            self.event("leases.expired", count=len(rows))
        return len(rows)

    def _open_leases(self, unit_id: int) -> int:
        return self.db.execute(
            "SELECT COUNT(*) c FROM leases WHERE unit_id=? AND state='open'",
            (unit_id,)).fetchone()["c"]

    def _accepted(self, unit_id: int) -> list[sqlite3.Row]:
        return self.db.execute(
            "SELECT * FROM results WHERE unit_id=? AND status='accepted' "
            "ORDER BY id", (unit_id,)).fetchall()

    def _reconsider(self, unit_id: int) -> None:
        """Put a unit back in the right state after anything happens to it."""
        unit = self.db.execute("SELECT * FROM units WHERE id=?",
                               (unit_id,)).fetchone()
        if unit is None or unit["state"] in ("done", "failed"):
            return
        have = len(self._accepted(unit_id))
        if have >= unit["replicas_wanted"]:
            return
        if self._open_leases(unit_id) == 0:
            self.db.execute("UPDATE units SET state='ready' WHERE id=?",
                            (unit_id,))

    def lease(self, worker: sqlite3.Row, max_units: int = 1,
              campaign_id: str | None = None) -> list[dict]:
        if worker["state"] != "active":
            raise ServerError(
                "this worker is quarantined: it returned a wrong answer to a "
                "unit with a known answer. Re-register to get a new id.", 403)
        self.reap_expired()
        caps = set(json.loads(worker["capabilities"]))
        if not caps:
            return []
        out: list[dict] = []
        max_units = max(1, min(int(max_units), 16))
        # Prove yourself, then work. A worker gets a known-answer unit as its
        # first job and roughly one in every twenty after that; the rest of the
        # time spiked units are left alone so they are not all spent on the
        # first volunteer to arrive.
        want_spike = (worker["spikes_passed"] * 20) <= worker["units_done"]
        for _ in range(max_units):
            q = ("SELECT u.* FROM units u JOIN campaigns c "
                 "ON c.id=u.campaign_id WHERE u.state='ready' "
                 "AND c.state='open' AND u.kind IN (%s) "
                 % ",".join("?" * len(caps)))
            args: list[Any] = sorted(caps)
            if campaign_id:
                q += "AND u.campaign_id=? "
                args.append(campaign_id)
            # Never hand the same worker a second copy of a unit it has already
            # answered: that would be a replica of itself and would prove
            # nothing.
            q += ("AND NOT EXISTS (SELECT 1 FROM results r WHERE r.unit_id=u.id "
                  "AND r.worker_id=?) ")
            args.append(worker["id"])
            order = "u.spike DESC" if want_spike else "u.spike ASC"
            unit = self.db.execute(
                q + f"ORDER BY {order}, u.campaign_id, u.seq LIMIT 1",
                args).fetchone()
            if unit is None:
                break
            want_spike = False
            camp = self.campaign(unit["campaign_id"])
            lease_id = "l_" + secrets.token_hex(10)
            now = _now()
            expires = now + camp["lease_seconds"]
            self.db.execute(
                "INSERT INTO leases(id,unit_id,worker_id,state,issued_at,"
                "expires_at) VALUES(?,?,?,'open',?,?)",
                (lease_id, unit["id"], worker["id"], now, expires))
            self.db.execute("UPDATE units SET state='leased' WHERE id=?",
                            (unit["id"],))
            out.append({
                "lease_id": lease_id,
                "unit_id": unit["id"],
                "campaign_id": unit["campaign_id"],
                "campaign_question": camp["question"],
                "seq": unit["seq"],
                "label": unit["label"],
                "kind": unit["kind"],
                "kind_version": P.UNIT_KINDS[unit["kind"]],
                "payload": json.loads(unit["payload"]),
                "inputs": json.loads(unit["inputs"]),
                "payload_sha256": unit["payload_sha256"],
                "expires_at": expires,
                "credit": camp["credit_per_unit"],
            })
        return out

    def abandon(self, worker: sqlite3.Row, lease_id: str,
                reason: str = "") -> dict:
        row = self.db.execute("SELECT * FROM leases WHERE id=?",
                              (lease_id,)).fetchone()
        if not row or row["worker_id"] != worker["id"]:
            raise ServerError("no such lease for this worker", 404)
        if row["state"] == "open":
            self.db.execute("UPDATE leases SET state='abandoned' WHERE id=?",
                            (lease_id,))
            self._reconsider(row["unit_id"])
            self.event("lease.abandoned", lease_id=lease_id,
                       worker_id=worker["id"], reason=reason[:200])
        return {"status": "abandoned"}

    # -------------------------------------------------------------- submit

    def submit(self, worker: sqlite3.Row, lease_id: str, result: dict,
               wall_seconds: float = 0.0, client_version: str = "") -> dict:
        lease = self.db.execute("SELECT * FROM leases WHERE id=?",
                                (lease_id,)).fetchone()
        if not lease or lease["worker_id"] != worker["id"]:
            raise ServerError("no such lease for this worker", 404)
        prior = self.db.execute("SELECT * FROM results WHERE lease_id=?",
                                (lease_id,)).fetchone()
        if prior:
            # Idempotent: a retried submit after a lost reply is not an error.
            return {"status": "duplicate", "unit_id": lease["unit_id"],
                    "credit_awarded": 0.0}
        if lease["state"] == "expired":
            # Accept it anyway if the unit still wants answers; throwing away
            # finished work because a laptop slept is worse than a late row.
            pass
        unit = self.db.execute("SELECT * FROM units WHERE id=?",
                               (lease["unit_id"],)).fetchone()
        camp = self.campaign(unit["campaign_id"])
        try:
            P.check_result_shape(unit["kind"], result)
        except P.ProtocolError as exc:
            self.db.execute("UPDATE leases SET state='rejected' WHERE id=?",
                            (lease_id,))
            self._reconsider(unit["id"])
            raise ServerError(f"malformed result: {exc}", 400) from exc

        tol = P.tolerance_for(unit["kind"], json.loads(camp["tolerance"]))
        # Credit is per candidate scored, not per unit: a spiked unit holds one
        # candidate and a batch holds forty, and paying the same for both would
        # make the contributors list a measure of luck.
        status = "accepted"
        credit = float(camp["credit_per_unit"]) * float(
            result.get("n_items", 1) or 1)
        spike_outcome = None

        if unit["spike"]:
            expected = json.loads(unit["expected"])
            cmp = P.compare(expected, result, tol)
            if cmp["agree"]:
                spike_outcome = "passed"
                self.db.execute(
                    "UPDATE workers SET spikes_passed=spikes_passed+1 "
                    "WHERE id=?", (worker["id"],))
            else:
                spike_outcome = "failed"
                status, credit = "rejected", 0.0
                self.db.execute(
                    "UPDATE workers SET spikes_failed=spikes_failed+1, "
                    "state='quarantined' WHERE id=?", (worker["id"],))
                self.event("worker.quarantined", worker_id=worker["id"],
                           unit_id=unit["id"], reason=cmp["reason"])
                self._quarantine_results(worker["id"])

        self.db.execute(
            "INSERT INTO results(unit_id,worker_id,lease_id,result,"
            "wall_seconds,client_version,status,submitted_at) "
            "VALUES(?,?,?,?,?,?,?,?)",
            (unit["id"], worker["id"], lease_id, P.canonical(result),
             float(wall_seconds or 0.0), client_version[:40], status, _now()))
        self.db.execute("UPDATE leases SET state='submitted' WHERE id=?",
                        (lease_id,))
        if status == "accepted":
            self.db.execute(
                "UPDATE workers SET units_done=units_done+1, credit=credit+?, "
                "seconds_donated=seconds_donated+? WHERE id=?",
                (credit, float(wall_seconds or 0.0), worker["id"]))

        decision = self._decide(unit["id"], camp, tol)
        return {"status": status, "unit_id": unit["id"],
                "credit_awarded": credit if status == "accepted" else 0.0,
                "spike": spike_outcome, "unit_state": decision["state"],
                "replicas_wanted": decision["replicas_wanted"]}

    def _quarantine_results(self, worker_id: str) -> None:
        """A worker that failed a spike has every answer it gave re-run.

        It is not that the other answers are known to be wrong. It is that they
        are no longer evidence, and a shortlist built on them would not be.
        """
        rows = self.db.execute(
            "SELECT id, unit_id FROM results WHERE worker_id=? AND "
            "status='accepted'", (worker_id,)).fetchall()
        for r in rows:
            self.db.execute("UPDATE results SET status='suspect' WHERE id=?",
                            (r["id"],))
            self.db.execute(
                "UPDATE units SET state='ready', consensus=NULL, "
                "finished_at=NULL WHERE id=? AND state='done'", (r["unit_id"],))
            self._reconsider(r["unit_id"])
        if rows:
            self.event("results.requeued", worker_id=worker_id,
                       count=len(rows))

    def _decide(self, unit_id: int, camp: sqlite3.Row,
                tol: dict[str, float]) -> dict:
        """Close a unit, ask for another replica, or leave it open."""
        unit = self.db.execute("SELECT * FROM units WHERE id=?",
                               (unit_id,)).fetchone()
        rows = self._accepted(unit_id)
        results = [json.loads(r["result"]) for r in rows]
        wanted = unit["replicas_wanted"]
        if not results:
            self._reconsider(unit_id)
            return {"state": unit["state"], "replicas_wanted": wanted}
        con = P.consensus(results, tol)
        if con["state"] == "split" and len(results) >= wanted:
            # Two honest-looking answers that disagree: buy one more opinion
            # rather than guess. Capped, so a pathological unit cannot eat the
            # network.
            if wanted < max(3, camp["quorum"] + 1):
                self.db.execute(
                    "UPDATE units SET replicas_wanted=?, state='ready' "
                    "WHERE id=?", (wanted + 1, unit_id))
                self.event("unit.divergent", unit_id=unit_id,
                           replicas_wanted=wanted + 1)
                for r in rows:
                    self.db.execute(
                        "UPDATE workers SET divergences=divergences+1 "
                        "WHERE id=?", (r["worker_id"],))
                return {"state": "ready", "replicas_wanted": wanted + 1}
            self.db.execute(
                "UPDATE units SET state='failed', consensus=?, finished_at=? "
                "WHERE id=?", (P.canonical(con), _now(), unit_id))
            self.event("unit.unresolved", unit_id=unit_id)
            return {"state": "failed", "replicas_wanted": wanted}
        if len(results) >= wanted and con["state"] in ("agreed", "majority"):
            self.db.execute(
                "UPDATE units SET state='done', consensus=?, finished_at=? "
                "WHERE id=?", (P.canonical(con), _now(), unit_id))
            if con["disagreeing_indices"]:
                for i in con["disagreeing_indices"]:
                    self.db.execute(
                        "UPDATE results SET status='suspect' WHERE id=?",
                        (rows[i]["id"],))
                    self.db.execute(
                        "UPDATE workers SET divergences=divergences+1 "
                        "WHERE id=?", (rows[i]["worker_id"],))
            return {"state": "done", "replicas_wanted": wanted}
        self._reconsider(unit_id)
        fresh = self.db.execute("SELECT state FROM units WHERE id=?",
                                (unit_id,)).fetchone()["state"]
        return {"state": fresh, "replicas_wanted": wanted}

    def waive_replication(self, cid: str) -> dict:
        """Accept the single answer on units that can never get a second.

        For a network with one machine. This is a weakening of the trust
        layer, so it is recorded rather than quietly applied: the unit's
        consensus says `redundancy_waived`, and the campaign carries an event
        saying how many units were closed this way and when. A reader of the
        published record can tell these apart from units two volunteers
        agreed on.
        """
        self.campaign(cid)
        rows = self.db.execute(
            "SELECT u.id FROM units u WHERE u.campaign_id=? AND u.state='ready'"
            " AND EXISTS (SELECT 1 FROM results r WHERE r.unit_id=u.id "
            "AND r.status='accepted')", (cid,)).fetchall()
        closed = 0
        for row in rows:
            results = [json.loads(r["result"]) for r in self._accepted(row["id"])]
            if not results:
                continue
            con = {"state": "single", "groups": 1,
                   "group_sizes": [len(results)], "winning_indices": [0],
                   "disagreeing_indices": [], "value": results[0],
                   "redundancy_waived": True,
                   "note": "one answer, accepted without a second opinion "
                           "because the operator waived replication"}
            self.db.execute(
                "UPDATE units SET state='done', consensus=?, finished_at=?, "
                "replicas_wanted=1 WHERE id=?",
                (P.canonical(con), _now(), row["id"]))
            closed += 1
        if closed:
            self.event("campaign.replication_waived", campaign_id=cid,
                       units=closed)
        return {"campaign_id": cid, "units_closed": closed}

    # --------------------------------------------------------------- views

    def awaiting_replica(self, cid: str | None = None) -> int:
        """Units that are answered once and are holding out for a second view.

        They look identical to unstarted work in a queue count, and they are
        not: no volunteer who has already answered one can be given it again,
        so on a network with a single machine these never complete. Counting
        them separately is what lets the dashboard and the client say which
        kind of waiting is going on.
        """
        q = ("SELECT COUNT(*) c FROM units u WHERE u.state='ready' "
             "AND EXISTS (SELECT 1 FROM results r WHERE r.unit_id=u.id "
             "AND r.status='accepted')")
        args: list[Any] = []
        if cid:
            q += " AND u.campaign_id=?"
            args.append(cid)
        return self.db.execute(q, args).fetchone()["c"]

    def stats(self) -> dict:
        u = self.db.execute(
            "SELECT state, COUNT(*) c FROM units GROUP BY state").fetchall()
        by_state = {r["state"]: r["c"] for r in u}
        tot = self.db.execute(
            "SELECT COUNT(*) units, COALESCE(SUM(wall_seconds),0) secs "
            "FROM results WHERE status='accepted'").fetchone()
        w = self.db.execute(
            "SELECT COUNT(*) n, SUM(state='active') active, "
            "SUM(state='quarantined') quarantined FROM workers").fetchone()
        active = self.db.execute(
            "SELECT COUNT(*) c FROM workers WHERE last_seen > ?",
            (_now() - 600,)).fetchone()["c"]
        return {
            "units": {"ready": by_state.get("ready", 0),
                      "awaiting_replica": self.awaiting_replica(),
                      "leased": by_state.get("leased", 0),
                      "done": by_state.get("done", 0),
                      "failed": by_state.get("failed", 0),
                      "total": sum(by_state.values())},
            "results_accepted": tot["units"],
            "compute_seconds": round(tot["secs"], 1),
            "workers": {"registered": w["n"] or 0,
                        "active_10min": active,
                        "quarantined": w["quarantined"] or 0},
            "campaigns": self.db.execute(
                "SELECT COUNT(*) c FROM campaigns").fetchone()["c"],
            "server_time": _now(),
        }

    def campaign_view(self, cid: str) -> dict:
        camp = self.campaign(cid)
        rows = self.db.execute(
            "SELECT state, COUNT(*) c FROM units WHERE campaign_id=? "
            "GROUP BY state", (cid,)).fetchall()
        by_state = {r["state"]: r["c"] for r in rows}
        total = sum(by_state.values())
        done = by_state.get("done", 0)
        agg = self.db.execute(
            "SELECT COUNT(*) n, COALESCE(SUM(r.wall_seconds),0) secs, "
            "COALESCE(AVG(r.wall_seconds),0) avg_secs FROM results r "
            "JOIN units u ON u.id=r.unit_id WHERE u.campaign_id=? "
            "AND r.status='accepted'", (cid,)).fetchone()
        return {
            "campaign_id": cid,
            "name": camp["name"],
            "kind": camp["kind"],
            "question": camp["question"],
            "state": camp["state"],
            "definition_sha256": camp["definition_sha256"],
            "definition": json.loads(camp["definition"]),
            "policy": {
                "credit_per_unit": camp["credit_per_unit"],
                "lease_seconds": camp["lease_seconds"],
                "replication_fraction": camp["replication_fraction"],
                "quorum": camp["quorum"],
                "spike_fraction": camp["spike_fraction"],
            },
            "units": {**{k: by_state.get(k, 0)
                         for k in ("ready", "leased", "done", "failed")},
                      "awaiting_replica": self.awaiting_replica(cid),
                      "total": total},
            "progress": round(done / total, 4) if total else 0.0,
            "results_accepted": agg["n"],
            "compute_seconds": round(agg["secs"], 1),
            "mean_unit_seconds": round(agg["avg_secs"], 2),
            "created_at": camp["created_at"],
        }

    def campaigns(self) -> list[dict]:
        return [self.campaign_view(r["id"]) for r in self.db.execute(
            "SELECT id FROM campaigns ORDER BY created_at DESC").fetchall()]

    def leaderboard(self, limit: int = 25) -> list[dict]:
        rows = self.db.execute(
            "SELECT name, platform, units_done, credit, seconds_donated, "
            "state, spikes_passed, spikes_failed, last_seen FROM workers "
            "WHERE units_done > 0 ORDER BY credit DESC, units_done DESC "
            "LIMIT ?", (int(limit),)).fetchall()
        return [dict(r) for r in rows]

    def results_view(self, cid: str, limit: int = 200,
                     only_done: bool = True) -> list[dict]:
        q = ("SELECT u.id, u.seq, u.label, u.state, u.spike, u.consensus "
             "FROM units u WHERE u.campaign_id=? ")
        if only_done:
            q += "AND u.state='done' "
        q += "ORDER BY u.seq LIMIT ?"
        out = []
        for r in self.db.execute(q, (cid, int(limit))).fetchall():
            con = json.loads(r["consensus"]) if r["consensus"] else None
            out.append({"unit_id": r["id"], "seq": r["seq"],
                        "label": r["label"], "state": r["state"],
                        "spike": bool(r["spike"]),
                        "agreement": con["state"] if con else None,
                        "replicas": sum(con["group_sizes"]) if con else 0,
                        "result": con.get("value") if con else None})
        return out

    def recent_events(self, limit: int = 50) -> list[dict]:
        return [{"at": r["at"], "kind": r["kind"],
                 "detail": json.loads(r["detail"])}
                for r in self.db.execute(
                    "SELECT * FROM events ORDER BY id DESC LIMIT ?",
                    (int(limit),)).fetchall()]
