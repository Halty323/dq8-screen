"""The donation loop, with a state the UI can read and controls it can press.

Behaviour that is deliberate:

  * It stops cleanly mid-unit. A volunteer who closes the app should not have
    to wait for a work unit to finish, and the server reissues an abandoned
    unit immediately rather than waiting for the deadline.
  * It backs off when there is no work, and backs off further when the server
    is unreachable, so a server that falls over is not hammered by every
    volunteer at once.
  * It runs the computation in the foreground of its own thread. The science
    is numpy inside one process; a 'sandbox' that only pretended to isolate it
    would be worse than saying plainly that this client runs dq8screen.
"""

from __future__ import annotations

import platform
import threading
import time
import traceback
from collections import deque
from pathlib import Path

from .. import __version__
from ..protocol import ProtocolError
from ..runners import RunnerError, run_unit
from .client import Client, ClientError


class Stopping(RuntimeError):
    """Raised inside a running unit when the volunteer has asked to stop.

    Without it a worker only notices between units, so stopping took as long
    as a unit had left -- minutes on a slow machine. The control panel's Stop
    button then blocked for twenty seconds and reported "stopped" while the
    thread was still working, which is what made the panel look broken.
    """


class Engine:
    def __init__(self, client: Client, *, threads: int = 1,
                 campaign_id: str | None = None, max_units: int = 0):
        self.client = client
        self.threads = max(1, int(threads))
        self.campaign_id = campaign_id
        self.max_units = int(max_units)  # 0 = no limit
        self.lock = threading.RLock()
        self._stop = threading.Event()
        self._pause = threading.Event()
        self._workers: list[threading.Thread] = []
        self.log: deque = deque(maxlen=200)
        self.history: deque = deque(maxlen=50)
        self.active: dict[str, dict] = {}
        self.started_at: float | None = None
        self.totals = {"units": 0, "items": 0, "credit": 0.0,
                       "seconds": 0.0, "errors": 0, "spikes_passed": 0,
                       "duplicates": 0}
        self.connection = {"state": "idle", "server": client.server,
                           "detail": ""}
        self.identity: dict = {}

    # ---------------------------------------------------------------- state

    def say(self, level: str, text: str) -> None:
        with self.lock:
            self.log.appendleft({"at": time.time(), "level": level,
                                 "text": text})

    def snapshot(self) -> dict:
        with self.lock:
            up = (time.time() - self.started_at) if self.started_at else 0.0
            return {
                "client_version": __version__,
                "machine": {"node": platform.node(),
                            "platform": f"{platform.system()} "
                                        f"{platform.machine()}",
                            "python": platform.python_version(),
                            "threads": self.threads},
                "running": self.is_running(),
                "stopping": self._stop.is_set() and self.is_running(),
                "paused": self._pause.is_set(),
                "uptime_seconds": round(up, 1),
                "connection": dict(self.connection),
                "identity": {k: v for k, v in self.identity.items()
                             if k != "token"},
                "totals": dict(self.totals),
                "active": list(self.active.values()),
                "history": list(self.history),
                "log": list(self.log)[:60],
                "cache_bytes": self.client.cache_size(),
                "state_dir": str(self.client.state_dir),
            }

    def is_running(self) -> bool:
        return any(t.is_alive() for t in self._workers)

    # ------------------------------------------------------------- controls

    def start(self) -> dict:
        if self.is_running():
            self._pause.clear()
            return {"running": True, "already": True}
        self._stop.clear()
        self._pause.clear()
        self.started_at = time.time()
        try:
            self._ensure_identity()
        except ClientError as exc:
            self.say("error", str(exc))
            with self.lock:
                self.connection = {"state": "unreachable",
                                   "server": self.client.server,
                                   "detail": str(exc)}
        self._workers = [
            threading.Thread(target=self._loop, args=(i,), daemon=True,
                             name=f"dq8net-worker-{i}")
            for i in range(self.threads)]
        for t in self._workers:
            t.start()
        self.say("info", f"donating on {self.threads} thread"
                         f"{'s' if self.threads > 1 else ''}")
        return {"running": True}

    def pause(self) -> dict:
        self._pause.set()
        self.say("info", "paused; will finish the unit in hand")
        return {"paused": True}

    def resume(self) -> dict:
        self._pause.clear()
        self.say("info", "resumed")
        return {"paused": False}

    def stop(self, timeout: float = 20.0) -> dict:
        """Ask every worker to stop, and tell the truth about whether they did.

        Workers now give up mid-unit, so this returns in about the time one
        candidate takes. A thread that is somehow still alive stays in
        _workers: reporting "stopped" while one ran meant the panel offered a
        Start button that would have added a second set of threads.
        """
        self._stop.set()
        for t in self._workers:
            t.join(timeout=timeout)
        self._workers = [t for t in self._workers if t.is_alive()]
        if self._workers:
            self.say("info", f"{len(self._workers)} thread(s) still finishing; "
                             "they will stop on their own")
            return {"running": True, "stopping": True}
        self.say("info", "stopped")
        return {"running": False}

    def set_threads(self, n: int) -> dict:
        n = max(1, min(int(n), 64))
        was = self.is_running()
        if n == self.threads:
            return {"threads": n}
        if was:
            self.stop()
        self.threads = n
        self.say("info", f"using {n} thread{'s' if n > 1 else ''}")
        if was:
            self.start()
        return {"threads": n}

    # ----------------------------------------------------------- the loop

    def _ensure_identity(self) -> None:
        """Register once per machine, whatever the thread count.

        Found by running two threads: both saw an empty identity, both
        registered, and the second overwrote the first's token while the first
        was holding a lease, so a finished unit could not be submitted. One
        lock, one identity.
        """
        with self.lock:
            if self.client.worker_id:
                return
            existing = self.client.identity_path.is_file()
            self.identity = self.client.load_or_register()
            self.say("info", f"{'donating as' if existing else 'registered as'}"
                             f" {self.identity['worker_id']}")

    def _loop(self, slot: int) -> None:
        idle_backoff, error_backoff = 5.0, 5.0
        while not self._stop.is_set():
            if self._pause.is_set():
                self._wait(1.0)
                continue
            if self.max_units and self.totals["units"] >= self.max_units:
                self.say("info", f"reached --max-units "
                                 f"{self.max_units}; stopping")
                self._stop.set()
                break
            try:
                self._ensure_identity()
                lease = self.client.lease(1, self.campaign_id)
                with self.lock:
                    self.connection = {"state": "connected",
                                       "server": self.client.server,
                                       "detail": ""}
                error_backoff = 5.0
            except ClientError as exc:
                with self.lock:
                    self.connection = {"state": "unreachable",
                                       "server": self.client.server,
                                       "detail": str(exc)}
                    self.totals["errors"] += 1
                if "quarantined" in str(exc):
                    self.say("error", "the server has quarantined this client: "
                                      "it returned a wrong answer to a unit "
                                      "with a known answer. Check this machine "
                                      "before donating again.")
                    self._stop.set()
                    break
                self.say("error", str(exc))
                self._wait(error_backoff)
                error_backoff = min(error_backoff * 2, 300.0)
                continue

            units = lease.get("units") or []
            if not units:
                wait = float(lease.get("backoff_seconds") or idle_backoff)
                with self.lock:
                    # The server says which kind of empty this is: a genuinely
                    # drained queue, or units this machine has already
                    # answered and is not allowed to check for itself.
                    self.connection["detail"] = str(
                        lease.get("idle_reason") or "no work queued")
                self._wait(min(max(wait, 5.0), 120.0))
                continue
            for unit in units:
                if self._stop.is_set():
                    self._give_back(unit, "client stopping")
                    break
                self._do_unit(slot, unit)

    def _wait(self, seconds: float) -> None:
        self._stop.wait(timeout=seconds)

    def _give_back(self, unit: dict, reason: str) -> None:
        try:
            self.client.abandon(unit["lease_id"], reason)
            self.say("info", f"unit {unit['unit_id']} handed back: {reason}")
        except ClientError:
            pass

    def _do_unit(self, slot: int, unit: dict) -> None:
        started = time.time()
        key = unit["lease_id"]
        total_items = len(unit.get("payload", {}).get("items") or [])
        with self.lock:
            self.active[key] = {
                "slot": slot, "unit_id": unit["unit_id"],
                "campaign_id": unit["campaign_id"], "kind": unit["kind"],
                "label": unit.get("label", ""), "items_total": total_items,
                "items_done": 0, "started_at": started, "best_coverage": None}

        def progress(done: int, total: int, last: dict) -> None:
            # Checked between candidates, so stopping costs at most one of
            # them. The unit is handed back, not thrown away.
            if self._stop.is_set():
                raise Stopping(f"stopped after {done} of {total}")
            with self.lock:
                a = self.active.get(key)
                if a:
                    a["items_done"] = done
                    cov = last.get("coverage_A2")
                    if cov is not None and (a["best_coverage"] is None
                                            or cov > a["best_coverage"]):
                        a["best_coverage"] = cov

        try:
            paths = self.client.fetch_inputs(unit)
            result = run_unit(unit["kind"], unit["payload"], paths,
                              progress=progress)
        except Stopping as exc:
            with self.lock:
                self.active.pop(key, None)
            self.say("info", f"unit {unit['unit_id']}: {exc}; handing it back")
            self._give_back(unit, str(exc))
            return
        except (ClientError, RunnerError, ProtocolError) as exc:
            with self.lock:
                self.active.pop(key, None)
                self.totals["errors"] += 1
            self.say("error", f"unit {unit['unit_id']}: {exc}")
            self._give_back(unit, str(exc)[:200])
            return
        except Exception as exc:  # noqa: BLE001 - a volunteer must not crash
            with self.lock:
                self.active.pop(key, None)
                self.totals["errors"] += 1
            self.say("error", f"unit {unit['unit_id']} crashed: "
                              f"{type(exc).__name__}: {exc}")
            self.say("debug", traceback.format_exc(limit=3))
            self._give_back(unit, f"{type(exc).__name__}: {exc}"[:200])
            return

        elapsed = time.time() - started
        try:
            ack = self.client.submit(unit["lease_id"], result, elapsed)
        except ClientError as exc:
            with self.lock:
                self.active.pop(key, None)
                self.totals["errors"] += 1
            self.say("error", f"could not submit unit {unit['unit_id']}: {exc}")
            return

        with self.lock:
            self.active.pop(key, None)
            if ack.get("status") == "duplicate":
                self.totals["duplicates"] += 1
            else:
                self.totals["units"] += 1
                self.totals["items"] += result.get("n_items", 0)
                self.totals["credit"] += float(ack.get("credit_awarded") or 0)
                self.totals["seconds"] += elapsed
            if ack.get("spike") == "passed":
                self.totals["spikes_passed"] += 1
            self.history.appendleft({
                "unit_id": unit["unit_id"],
                "campaign_id": unit["campaign_id"],
                "label": unit.get("label", ""),
                "items": result.get("n_items", 0),
                "seconds": round(elapsed, 2),
                "max_coverage_A2": result.get("max_coverage_A2"),
                "max_specificity": result.get("max_specificity"),
                "passing": result.get("passing", 0),
                "status": ack.get("status"),
                "spike": ack.get("spike"),
                "credit": ack.get("credit_awarded", 0),
                "finished_at": time.time()})
        rate = result.get("n_items", 0) / elapsed if elapsed else 0
        note = f" [known-answer control {ack['spike']}]" if ack.get("spike") else ""
        self.say("ok", f"unit {unit['unit_id']}: {result.get('n_items')} scored "
                       f"in {elapsed:.1f}s ({rate:.1f}/s), best coverage "
                       f"{result.get('max_coverage_A2')} A^2, "
                       f"{result.get('passing')} passing{note}")


def default_threads() -> int:
    """Leave the machine usable: half the cores, at least one."""
    import os
    return max(1, (os.cpu_count() or 2) // 2)


def state_dir_for(server: str, base: Path | None = None) -> Path:
    """One identity per server, so a test server cannot spend real credit."""
    import hashlib
    from .client import default_state_dir
    tag = hashlib.sha256(server.encode()).hexdigest()[:8]
    return Path(base or default_state_dir()) / tag
