"""The server's state machine: leases, deadlines, redundancy, spikes.

These run against an in-memory store with synthetic work units, so they are
fast and do not need a structure download. The real geometry is exercised in
test_net_endtoend.py.
"""

import json
import time

import pytest

from dq8net import protocol as P
from dq8net.server.store import ServerError, Store


def result(**over):
    base = {"n_items": 1, "sum_coverage_A2": 10.0, "max_coverage_A2": 10.0,
            "sum_total_buried_A2": 12.0, "mean_specificity": 0.8,
            "max_specificity": 0.8, "sum_hard_clashes": 0, "passing": 0}
    base.update(over)
    return base


@pytest.fixture()
def store():
    s = Store(":memory:")
    yield s
    s.close()


def campaign(store, **policy):
    sha = store.put_input("target.pdb", b"ATOM  ")
    defn = {"name": "test", "kind": "cover-score", "question": "q",
            "policy": {"lease_seconds": 3600, **policy}}
    reg = store.register_campaign(defn)
    return reg["campaign_id"], sha


def unit(sha, n=1, **over):
    u = {"payload": {"target": "target.pdb", "items": [{"id": str(i)}
                                                       for i in range(n)]},
         "inputs": [{"name": "target.pdb", "sha256": sha}]}
    u.update(over)
    return u


def worker(store, name="w"):
    ident = store.register_worker(name, capabilities=["cover-score"])
    return store.authenticate(ident["worker_id"], ident["token"]), ident


# ------------------------------------------------------------- campaigns

def test_campaign_id_is_the_definition_hash_and_registering_twice_is_a_no_op(store):
    cid, _ = campaign(store)
    again = store.register_campaign(
        {"name": "test", "kind": "cover-score", "question": "q",
         "policy": {"lease_seconds": 3600}})
    assert again["campaign_id"] == cid and not again["created"]
    changed = store.register_campaign(
        {"name": "test", "kind": "cover-score", "question": "a different one",
         "policy": {"lease_seconds": 3600}})
    assert changed["campaign_id"] != cid, \
        "a changed definition must be a different campaign"


def test_an_unknown_unit_kind_is_refused(store):
    with pytest.raises(ServerError):
        store.register_campaign({"name": "x", "kind": "fold-everything"})


def test_units_carry_the_payload_hash_the_client_will_check(store):
    cid, sha = campaign(store)
    store.add_units(cid, [unit(sha)])
    w, _ = worker(store)
    leased = store.lease(w)[0]
    assert leased["payload_sha256"] == P.payload_digest(
        "cover-score", leased["payload"], leased["inputs"])


def test_a_unit_cannot_reference_an_input_that_was_never_uploaded(store):
    cid, _ = campaign(store)
    with pytest.raises(ServerError):
        store.add_units(cid, [unit("f" * 64)])


# ---------------------------------------------------------------- leases

def test_one_unit_is_leased_once_and_then_the_queue_is_empty(store):
    cid, sha = campaign(store)
    store.add_units(cid, [unit(sha)])
    a, _ = worker(store, "a")
    b, _ = worker(store, "b")
    assert len(store.lease(a)) == 1
    assert store.lease(b) == [], "a leased unit must not go out twice"


def test_an_expired_lease_is_reissued(store):
    cid, sha = campaign(store, lease_seconds=0)
    store.add_units(cid, [unit(sha)])
    a, _ = worker(store, "a")
    b, _ = worker(store, "b")
    store.lease(a)
    time.sleep(0.01)
    assert len(store.lease(b)) == 1, "a deadline that passes must requeue"


def test_abandoning_requeues_at_once(store):
    cid, sha = campaign(store)
    store.add_units(cid, [unit(sha)])
    a, _ = worker(store, "a")
    b, _ = worker(store, "b")
    leased = store.lease(a)[0]
    store.abandon(a, leased["lease_id"], "closing the laptop")
    assert len(store.lease(b)) == 1


def test_a_worker_is_never_given_a_unit_it_has_already_answered(store):
    cid, sha = campaign(store)
    store.add_units(cid, [unit(sha, replicas_wanted=2)])
    a, _ = worker(store, "a")
    first = store.lease(a)[0]
    store.submit(a, first["lease_id"], result())
    assert store.lease(a) == [], \
        "a replica from the same machine proves nothing"


def test_capabilities_gate_what_is_leased(store):
    cid, sha = campaign(store)
    store.add_units(cid, [unit(sha)])
    ident = store.register_worker("old client", capabilities=[])
    w = store.authenticate(ident["worker_id"], ident["token"])
    assert store.lease(w) == []


def test_a_paused_campaign_stops_handing_out_work(store):
    cid, sha = campaign(store)
    store.add_units(cid, [unit(sha), unit(sha)])
    w, _ = worker(store)
    store.set_campaign_state(cid, "paused")
    assert store.lease(w) == []
    store.set_campaign_state(cid, "open")
    assert len(store.lease(w)) == 1


# ---------------------------------------------------------------- submit

def test_submitting_twice_on_one_lease_is_counted_once(store):
    cid, sha = campaign(store)
    store.add_units(cid, [unit(sha)])
    w, ident = worker(store)
    leased = store.lease(w)[0]
    first = store.submit(w, leased["lease_id"], result())
    second = store.submit(w, leased["lease_id"], result())
    assert first["status"] == "accepted"
    assert second["status"] == "duplicate" and second["credit_awarded"] == 0
    row = store.db.execute("SELECT units_done FROM workers WHERE id=?",
                           (ident["worker_id"],)).fetchone()
    assert row["units_done"] == 1


def test_a_malformed_result_is_refused_and_the_unit_comes_back(store):
    cid, sha = campaign(store)
    store.add_units(cid, [unit(sha)])
    a, _ = worker(store, "a")
    b, _ = worker(store, "b")
    leased = store.lease(a)[0]
    with pytest.raises(ServerError):
        store.submit(a, leased["lease_id"], {"nonsense": True})
    assert len(store.lease(b)) == 1


def test_credit_is_per_candidate_not_per_unit(store):
    cid, sha = campaign(store, credit_per_unit=1.0)
    store.add_units(cid, [unit(sha, n=40)])
    w, _ = worker(store)
    leased = store.lease(w)[0]
    ack = store.submit(w, leased["lease_id"], result(n_items=40))
    assert ack["credit_awarded"] == 40.0


# ----------------------------------------------------------- redundancy

def test_two_agreeing_replicas_close_a_unit(store):
    cid, sha = campaign(store)
    store.add_units(cid, [unit(sha, replicas_wanted=2)])
    a, _ = worker(store, "a")
    b, _ = worker(store, "b")
    store.submit(a, store.lease(a)[0]["lease_id"], result())
    ack = store.submit(b, store.lease(b)[0]["lease_id"],
                       result(max_coverage_A2=10.1))
    assert ack["unit_state"] == "done"
    view = store.results_view(cid)[0]
    assert view["agreement"] == "agreed" and view["replicas"] == 2


def test_two_disagreeing_replicas_buy_a_third_opinion(store):
    cid, sha = campaign(store)
    store.add_units(cid, [unit(sha, replicas_wanted=2)])
    a, _ = worker(store, "a")
    b, _ = worker(store, "b")
    c, _ = worker(store, "c")
    store.submit(a, store.lease(a)[0]["lease_id"], result())
    ack = store.submit(b, store.lease(b)[0]["lease_id"],
                       result(max_coverage_A2=800.0))
    assert ack["unit_state"] == "ready" and ack["replicas_wanted"] == 3
    final = store.submit(c, store.lease(c)[0]["lease_id"],
                         result(max_coverage_A2=10.05))
    assert final["unit_state"] == "done"
    view = store.results_view(cid)[0]
    assert view["agreement"] == "majority"
    assert view["result"]["max_coverage_A2"] == 10.0, \
        "the majority answer wins, not the first or the last"


def test_a_unit_nobody_can_agree_on_is_marked_unresolved_not_guessed(store):
    cid, sha = campaign(store)
    store.add_units(cid, [unit(sha, replicas_wanted=2)])
    names = "abcd"
    workers = [worker(store, n)[0] for n in names]
    for i, w in enumerate(workers):
        leased = store.lease(w)
        if not leased:
            break
        store.submit(w, leased[0]["lease_id"],
                     result(max_coverage_A2=100.0 * (i + 1)))
    state = store.db.execute("SELECT state FROM units").fetchone()["state"]
    assert state == "failed"
    assert store.campaign_view(cid)["units"]["failed"] == 1


# --------------------------------------------------------------- spikes

def test_a_spike_is_handed_out_first_and_a_right_answer_passes(store):
    cid, sha = campaign(store)
    store.add_units(cid, [unit(sha), unit(sha, spike=True, expected=result())])
    w, ident = worker(store)
    leased = store.lease(w)[0]
    assert "spike" not in json.dumps(leased), \
        "a client must not be able to tell a spike from real work"
    ack = store.submit(w, leased["lease_id"], result())
    assert ack["spike"] == "passed"
    row = store.db.execute("SELECT spikes_passed, state FROM workers WHERE id=?",
                           (ident["worker_id"],)).fetchone()
    assert row["spikes_passed"] == 1 and row["state"] == "active"


def test_a_wrong_answer_to_a_known_answer_unit_quarantines_the_worker(store):
    cid, sha = campaign(store)
    store.add_units(cid, [unit(sha, spike=True, expected=result()), unit(sha)])
    w, ident = worker(store)
    leased = store.lease(w)[0]
    store.submit(w, leased["lease_id"], result(max_coverage_A2=999.0))
    row = store.db.execute("SELECT state, spikes_failed FROM workers WHERE id=?",
                           (ident["worker_id"],)).fetchone()
    assert row["state"] == "quarantined" and row["spikes_failed"] == 1
    # Every request re-reads the worker, so the next lease is refused.
    fresh = store.authenticate(ident["worker_id"], ident["token"])
    with pytest.raises(ServerError) as exc:
        store.lease(fresh)
    assert exc.value.status == 403
    assert store.stats()["workers"]["quarantined"] == 1


def test_quarantine_requeues_everything_that_worker_had_answered(store):
    """A liar's earlier answers stop being evidence, even if they looked fine."""
    cid, sha = campaign(store)
    # Two real units first, then the spike: the worker builds a record, and
    # then fails the control.
    store.add_units(cid, [unit(sha), unit(sha)])
    w, ident = worker(store)
    for leased in store.lease(w, 2):
        store.submit(w, leased["lease_id"], result())
    assert store.campaign_view(cid)["units"]["done"] == 2

    store.add_units(cid, [unit(sha, spike=True, expected=result())])
    fresh = store.authenticate(ident["worker_id"], ident["token"])
    spike = store.lease(fresh)[0]
    store.submit(fresh, spike["lease_id"], result(max_coverage_A2=12345.0))

    view = store.campaign_view(cid)
    assert view["units"]["done"] == 0, "its finished units go back in the queue"
    assert view["units"]["ready"] >= 2
    suspect = store.db.execute(
        "SELECT COUNT(*) c FROM results WHERE status='suspect'").fetchone()["c"]
    assert suspect == 2


def test_a_spike_without_an_expected_answer_is_refused(store):
    cid, sha = campaign(store)
    with pytest.raises(ServerError):
        store.add_units(cid, [unit(sha, spike=True)])
