"""The client side: the PDB writer it depends on, and the control panel."""

from __future__ import annotations

import json
import time
from pathlib import Path

import numpy as np
import pytest

from dq8net.worker.app import serve_panel
from dq8net.worker.client import Client
from dq8net.worker.engine import Engine, state_dir_for
from dq8screen import structure as S

SAMPLE = """\
ATOM      1  N   MET A   1      11.104  13.207  10.000  1.00  0.00           N
ATOM      2  CA  MET A   1      12.560  13.207  10.000  1.00  0.00           C
ATOM      3  C   MET A   1      13.000  14.650  10.000  1.00  0.00           C
ATOM      4  N   GLY A   2A     14.300  14.900  10.100  1.00  0.00           N
ATOM      5  CA  GLY A   2A     15.000  16.100  10.200  1.00  0.00           C
ATOM      6  N   SER B   7      20.000  20.000  20.000  1.00  0.00           N
ATOM      7  CA ASER B   7      21.000  20.000  20.000  1.00  0.00           C
"""


def test_write_pdb_round_trips_including_insertion_codes_and_chains():
    """The server sends atoms, not a recipe, so the writer must be exact."""
    res = S.parse_pdb(SAMPLE)
    back = S.parse_pdb(S.write_pdb(res))
    assert [r.key for r in res] == [r.key for r in back]
    assert [r.atom_names for r in res] == [r.atom_names for r in back]
    assert [r.elements for r in res] == [r.elements for r in back]
    a = np.concatenate([r.coords for r in res])
    b = np.concatenate([r.coords for r in back])
    assert np.abs(a - b).max() == 0.0
    assert any(r.resid == "2A" for r in back), "insertion code lost"


def test_write_pdb_separates_chains_with_ter():
    text = S.write_pdb(S.parse_pdb(SAMPLE))
    assert text.count("TER") == 2, "one between the chains, one at the end"
    assert text.rstrip().endswith("END")


def test_each_server_gets_its_own_identity(tmp_path):
    a = state_dir_for("http://a.example", tmp_path)
    b = state_dir_for("http://b.example", tmp_path)
    assert a != b, "a test server must not be able to spend real credit"


def _panel(tmp_path):
    client = Client("http://127.0.0.1:1", state_dir=tmp_path / "w")
    engine = Engine(client, threads=1)
    httpd, _, url = serve_panel(engine, port=0, token="secret")
    return engine, httpd, httpd.server_address[1]


def test_the_panel_refuses_requests_without_its_token(tmp_path):
    import urllib.error
    import urllib.request
    engine, httpd, port = _panel(tmp_path)
    try:
        with pytest.raises(urllib.error.HTTPError) as exc:
            urllib.request.urlopen(f"http://127.0.0.1:{port}/api/state",
                                   timeout=5)
        assert exc.value.code == 403
        with urllib.request.urlopen(
                f"http://127.0.0.1:{port}/api/state?t=secret", timeout=5) as r:
            state = json.loads(r.read())
        assert state["worker"]["running"] is False
        assert "token" not in json.dumps(state["worker"]["identity"])
    finally:
        httpd.shutdown()


def test_the_panel_page_is_served_with_the_token_filled_in(tmp_path):
    import urllib.request
    engine, httpd, port = _panel(tmp_path)
    try:
        with urllib.request.urlopen(f"http://127.0.0.1:{port}/",
                                    timeout=5) as r:
            page = r.read().decode()
        assert "__PANEL_TOKEN__" not in page
        assert 'window.PANEL_TOKEN = "secret"' in page
    finally:
        httpd.shutdown()


def test_an_unreachable_server_is_reported_not_crashed(tmp_path):
    client = Client("http://127.0.0.1:1", state_dir=tmp_path / "w",
                    timeout=1.0)
    engine = Engine(client, threads=1)
    engine.start()
    import time
    time.sleep(1.0)
    engine.stop(timeout=5)
    snap = engine.snapshot()
    assert snap["connection"]["state"] == "unreachable"
    assert snap["totals"]["units"] == 0
    assert any(entry["level"] == "error" for entry in snap["log"])


# --------------------------------------------------- a client that goes away
#
# Reported from a real run on 16 Dec 2026: a successful session (52 units,
# 2,002 candidates, no lost work) printed hundreds of BrokenPipeError
# tracebacks from the control panel. Two faults, both pinned below.

def _slow_panel(tmp_path, seconds=1.5):
    client = Client("http://127.0.0.1:1", state_dir=tmp_path / "w")
    engine = Engine(client, threads=1)
    engine.stop = lambda *a, **k: (time.sleep(seconds), {"running": False})[1]
    httpd, _, _ = serve_panel(engine, port=0, token="tok")
    return engine, httpd, httpd.server_address[1]


def test_a_client_that_hangs_up_mid_request_prints_nothing(tmp_path, capfd):
    """Closing the tab during a slow action is an event, not an error."""
    import socket
    engine, httpd, port = _slow_panel(tmp_path)
    try:
        s = socket.create_connection(("127.0.0.1", port), timeout=5)
        s.sendall(b"POST /api/stop?t=tok HTTP/1.1\r\nHost: x\r\n"
                  b"Content-Length: 2\r\nContent-Type: application/json\r\n"
                  b"\r\n{}")
        time.sleep(0.2)
        s.close()
        time.sleep(2.5)
    finally:
        httpd.shutdown()
    err = capfd.readouterr().err
    assert "BrokenPipeError" not in err, err
    assert "Traceback" not in err, err


def test_an_unparseable_body_is_answered_not_raised(tmp_path):
    import urllib.error
    import urllib.request
    engine, httpd, port = _slow_panel(tmp_path, seconds=0)
    try:
        req = urllib.request.Request(
            f"http://127.0.0.1:{port}/api/threads?t=tok", data=b"{not json",
            method="POST")
        with pytest.raises(urllib.error.HTTPError) as exc:
            urllib.request.urlopen(req, timeout=5)
        assert exc.value.code == 400
    finally:
        httpd.shutdown()


def test_a_bad_token_still_reads_the_body(tmp_path):
    """An unread body on a keep-alive connection desynchronises the next one."""
    import socket
    engine, httpd, port = _slow_panel(tmp_path, seconds=0)
    try:
        s = socket.create_connection(("127.0.0.1", port), timeout=5)
        s.sendall(b"POST /api/pause?t=wrong HTTP/1.1\r\nHost: x\r\n"
                  b"Content-Length: 14\r\n\r\n{\"threads\": 2}")
        s.sendall(b"GET /api/state?t=tok HTTP/1.1\r\nHost: x\r\n\r\n")
        data = b""
        s.settimeout(5)
        for _ in range(20):
            chunk = s.recv(65536)
            if not chunk:
                break
            data += chunk
            if data.count(b"HTTP/1.0 ") + data.count(b"HTTP/1.1 ") >= 2:
                break
        s.close()
        assert b"403" in data and b"200" in data, data[:300]
    finally:
        httpd.shutdown()


# ----------------------------------------------- stopping, promptly and truly

class _Stub(Client):
    """Hands out one long unit, for ever."""

    def load_or_register(self):
        self.worker_id, self.token = "w_test", "t"
        return {"worker_id": "w_test"}

    def lease(self, *a, **k):
        return {"units": [{"lease_id": "l1", "unit_id": 1, "campaign_id": "c",
                           "kind": "cover-score", "label": "", "inputs": [],
                           "payload": {"items": [{"id": i} for i in range(40)]},
                           "payload_sha256": "x"}]}

    def fetch_inputs(self, unit):
        return {}

    def abandon(self, *a, **k):
        self.abandoned = True
        return {}

    submitted = 0

    def submit(self, *a, **k):
        type(self).submitted += 1
        return {"status": "accepted", "credit_awarded": 1.0}


def test_stop_gives_up_mid_unit_and_hands_the_unit_back(tmp_path, monkeypatch):
    """Before the fix this took as long as the unit had left -- minutes."""
    from dq8net.worker import engine as engine_module

    def slow_run(kind, payload, inputs, progress=None):
        for i in range(40):
            time.sleep(0.25)
            if progress:
                progress(i + 1, 40, {"coverage_A2": 1.0})
        raise AssertionError("the unit should have been abandoned")

    monkeypatch.setattr(engine_module, "run_unit", slow_run)
    client = _Stub("http://127.0.0.1:1", state_dir=tmp_path / "w")
    engine = Engine(client, threads=1)
    engine.start()
    time.sleep(1.0)
    began = time.time()
    out = engine.stop()
    took = time.time() - began
    assert took < 3.0, f"stopping took {took:.1f}s"
    assert out == {"running": False}
    assert getattr(client, "abandoned", False), "the lease must be handed back"
    assert client.submitted == 0, "a unit given up on must not be submitted"
    assert engine.snapshot()["totals"]["errors"] == 0, \
        "a deliberate stop is not an error"


def test_stop_does_not_claim_to_have_stopped_a_thread_that_is_still_running(
        tmp_path, monkeypatch):
    """Claiming it had stopped offered a Start button that doubled the threads."""
    from dq8net.worker import engine as engine_module

    def stuck_run(kind, payload, inputs, progress=None):
        time.sleep(3.0)      # never calls progress, so never sees the stop
        return {"n_items": 1, "max_coverage_A2": 1.0, "max_specificity": 1.0,
                "passing": 0}

    monkeypatch.setattr(engine_module, "run_unit", stuck_run)
    client = _Stub("http://127.0.0.1:1", state_dir=tmp_path / "w")
    engine = Engine(client, threads=1)
    engine.start()
    time.sleep(0.5)
    out = engine.stop(timeout=0.5)
    assert out["running"] is True and out["stopping"] is True
    assert engine.is_running(), "it is still running, and must say so"
    engine.stop(timeout=10)
