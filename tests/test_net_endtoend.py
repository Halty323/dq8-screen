"""Server, HTTP and client together, on the real DQ8 geometry.

The structure downloads are cached under campaigns/dq8-tcr-footprint/_work,
which the footprint campaign already populates; these tests are skipped when
neither a cache nor the network is available, so the suite still runs offline.
"""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from dq8net import runners
from dq8net.protocol import payload_digest
from dq8net.server.api import Api
from dq8net.server.campaigns import (FOOTPRINT_JSON, build_null_campaign,
                                     prepare_inputs, thresholds)
from dq8net.server.http import serve
from dq8net.server.store import Store
from dq8net.worker.client import Client, ClientError
from dq8net.worker.engine import Engine

CACHE = Path(__file__).resolve().parents[1] / "campaigns/dq8-tcr-footprint/_work/structures"

# What cover-track.md records for the known-answer control: T1D3 in its
# crystallographic pose, superposed into 1JK8's frame.
CONTROL_COVERAGE_A2 = 878.7
CONTROL_SPECIFICITY = 0.9737


def _available() -> bool:
    if not FOOTPRINT_JSON.is_file():
        return False
    if all((CACHE / f"{p}.pdb").is_file() for p in ("1JK8", "6DFX")):
        return True
    try:  # a download is allowed, but the suite must not fail without one
        from dq8screen.footprint import fetch
        fetch("1JK8", CACHE)
        fetch("6DFX", CACHE)
        return True
    except Exception:  # noqa: BLE001
        return False


pytestmark = pytest.mark.skipif(
    not _available(),
    reason="needs 1JK8 and 6DFX, cached or downloadable from files.rcsb.org")


@pytest.fixture()
def seeded(tmp_path):
    # Per test, not per module: several of these drain the queue or corrupt an
    # input on purpose, and a shared queue would make them order-dependent.
    store = Store(tmp_path / "net.sqlite3")
    out = build_null_campaign(store, CACHE, poses=6, poses_per_unit=3,
                              spike_every=2)
    yield store, out
    store.close()


def test_the_known_answer_control_reproduces_the_published_number(seeded):
    """The spike's expected answer is the published one, to a tenth of an A^2.

    Two chain-mapping bugs in this project were only ever caught by this
    control, so the server computes it at build time and compares every
    volunteer against it.
    """
    store, out = seeded
    e = out["spike_expected"]
    assert e["coverage_A2"] == pytest.approx(CONTROL_COVERAGE_A2, abs=0.2)
    assert e["specificity"] == pytest.approx(CONTROL_SPECIFICITY, abs=0.001)


def test_a_volunteer_scores_real_units_over_http(seeded, tmp_path):
    store, out = seeded
    api = Api(store, "admin-token")
    httpd, _ = serve(api, "127.0.0.1", 0, quiet=True)
    port = httpd.server_address[1]
    try:
        client = Client(f"http://127.0.0.1:{port}", state_dir=tmp_path / "w",
                        name="test-volunteer")
        engine = Engine(client, threads=1, max_units=3)
        engine.start()
        for t in engine._workers:
            t.join(timeout=240)
        engine.stop()
    finally:
        httpd.shutdown()

    assert engine.totals["errors"] == 0, list(engine.log)
    assert engine.totals["units"] == 3
    assert engine.totals["spikes_passed"] >= 1, \
        "the first unit a new volunteer gets must be a known-answer control"

    done = [r for r in store.results_view(out["campaign_id"]) if r["result"]]
    assert done, "the server recorded nothing"
    spikes = [r for r in done if r["spike"]]
    assert spikes and spikes[0]["result"]["max_coverage_A2"] == pytest.approx(
        CONTROL_COVERAGE_A2, abs=0.2)

    # The registered expectation: random orientations do not clear the bar.
    randoms = [r for r in done if not r["spike"]]
    assert all(r["result"]["passing"] == 0 for r in randoms), \
        "a random pose passing every criterion is a bug, not a discovery"
    assert all(r["result"]["max_coverage_A2"] < thresholds()["coverage_A2"]
               for r in randoms)


def test_a_client_refuses_a_payload_that_does_not_match_its_hash(seeded,
                                                                 tmp_path):
    store, out = seeded
    api = Api(store, "admin-token")
    httpd, _ = serve(api, "127.0.0.1", 0, quiet=True)
    port = httpd.server_address[1]
    try:
        client = Client(f"http://127.0.0.1:{port}", state_dir=tmp_path / "w2")
        client.load_or_register()
        unit = client.lease()["units"][0]
        tampered = json.loads(json.dumps(unit))
        tampered["payload"]["method"]["probe_radius_A"] = 2.0
        with pytest.raises(ClientError, match="payload hash mismatch"):
            client.fetch_inputs(tampered)
        # ... and the untouched unit is accepted.
        paths = client.fetch_inputs(unit)
        assert set(paths) == {i["name"] for i in unit["inputs"]}
    finally:
        httpd.shutdown()


def test_an_input_served_under_a_wrong_hash_is_rejected(seeded, tmp_path):
    """The client trusts hashes, not the server."""
    store, out = seeded
    store.db.execute("UPDATE inputs SET bytes=? WHERE name='footprint.json'",
                     (b"not the footprint", ))
    api = Api(store, "admin-token")
    httpd, _ = serve(api, "127.0.0.1", 0, quiet=True)
    port = httpd.server_address[1]
    try:
        client = Client(f"http://127.0.0.1:{port}", state_dir=tmp_path / "w3")
        client.load_or_register()
        unit = client.lease()["units"][0]
        with pytest.raises(ClientError, match="does not match its hash"):
            client.fetch_inputs(unit)
    finally:
        httpd.shutdown()
        store.db.execute("UPDATE inputs SET bytes=? WHERE name='footprint.json'",
                         (FOOTPRINT_JSON.read_bytes(), ))


def test_two_clients_on_the_same_unit_agree_to_the_decimal(tmp_path):
    """Determinism is what makes redundancy mean anything.

    If honest clients disagreed, every sampled replica would look like a lie
    and the trust layer would be noise.
    """
    store = Store(tmp_path / "det.sqlite3")
    prep = prepare_inputs(store, CACHE)
    payload = {
        "target": "target.pdb", "target_sha256": prep["target_sha256"],
        "footprint": "footprint.json",
        "method": {"probe_radius_A": 1.4, "sasa_points_per_atom": 256,
                   "clash_distance_A": 2.2, "touch_distance_A": 3.2},
        "thresholds": thresholds(),
        "items": [{"id": "p1", "candidate": "control-T1D3.pdb",
                   "pose": {"mode": "random-rotation", "seed": 7}}],
    }
    files = {}
    for name, sha in (("target.pdb", prep["target_sha256"]),
                      ("footprint.json", prep["footprint_sha256"]),
                      ("control-T1D3.pdb", prep["control_sha256"])):
        p = tmp_path / name
        p.write_bytes(bytes(store.get_input(sha)["bytes"]))
        files[name] = p
    first = runners.run_unit("cover-score", payload, files)
    runners._TARGET_CACHE.clear()  # a second client, cold
    second = runners.run_unit("cover-score", payload, files)
    assert first["items"][0]["coverage_A2"] == second["items"][0]["coverage_A2"]
    assert first["max_specificity"] == second["max_specificity"]
    assert first["sum_total_buried_A2"] == second["sum_total_buried_A2"]
    store.close()


def test_the_prepared_target_carries_every_footprint_residue(tmp_path):
    store = Store(tmp_path / "prep.sqlite3")
    prep = prepare_inputs(store, CACHE)
    fp = json.loads(FOOTPRINT_JSON.read_text())
    target = bytes(store.get_input(prep["target_sha256"])["bytes"]).decode()
    from dq8screen import structure as S
    labels = {f"{r.chain}/{r.resid}/{r.name}" for r in S.parse_pdb(target)}
    assert set(fp["residues"]) <= labels
    assert prep["superposition_rmsd_A"] < 1.0, \
        "the control receptor must be superposed, not renumbered"
    store.close()


def test_payload_digest_of_a_real_unit_matches_what_the_server_stored(seeded):
    store, out = seeded
    row = store.db.execute(
        "SELECT payload, inputs, payload_sha256, kind FROM units LIMIT 1"
    ).fetchone()
    assert payload_digest(row["kind"], json.loads(row["payload"]),
                          json.loads(row["inputs"])) == row["payload_sha256"]
