"""The client side: the PDB writer it depends on, and the control panel."""

from __future__ import annotations

import json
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
