"""The contract: hashing, result checking, agreement and consensus."""

import pytest

from dq8net import protocol as P


def test_payload_digest_covers_inputs_and_order():
    payload = {"items": [{"id": "a"}], "method": {"probe_radius_A": 1.4}}
    a = [{"name": "target.pdb", "sha256": "a" * 64},
         {"name": "footprint.json", "sha256": "b" * 64}]
    b = list(reversed(a))
    assert P.payload_digest("cover-score", payload, a) == \
        P.payload_digest("cover-score", payload, b), "input order must not matter"
    c = [{"name": "target.pdb", "sha256": "c" * 64}, a[1]]
    assert P.payload_digest("cover-score", payload, a) != \
        P.payload_digest("cover-score", payload, c), \
        "a different target must change the digest"
    other = {**payload, "method": {"probe_radius_A": 1.5}}
    assert P.payload_digest("cover-score", other, a) != \
        P.payload_digest("cover-score", payload, a)


def _result(**over):
    base = {"n_items": 2, "sum_coverage_A2": 100.0, "max_coverage_A2": 60.0,
            "sum_total_buried_A2": 150.0, "mean_specificity": 0.9,
            "max_specificity": 0.95, "sum_hard_clashes": 0, "passing": 0}
    base.update(over)
    return base


def test_result_shape_is_checked():
    P.check_result_shape("cover-score", _result())
    bad = _result()
    del bad["passing"]
    with pytest.raises(P.ProtocolError):
        P.check_result_shape("cover-score", bad)
    with pytest.raises(P.ProtocolError):
        P.check_result_shape("cover-score", _result(max_coverage_A2="big"))
    with pytest.raises(P.ProtocolError):
        P.check_result_shape("cover-score", _result(
            mean_specificity=float("nan")))


def test_tolerance_allows_float_noise_but_not_a_different_answer():
    tol = P.tolerance_for("cover-score")
    near = _result(max_coverage_A2=60.0 + 0.1)
    assert P.compare(_result(), near, tol)["agree"]
    far = _result(max_coverage_A2=61.0)
    cmp = P.compare(_result(), far, tol)
    assert not cmp["agree"]
    assert cmp["field"] == "max_coverage_A2"
    assert "differs by 1" in cmp["reason"]


def test_integer_fields_have_no_tolerance():
    tol = P.tolerance_for("cover-score")
    assert not P.compare(_result(), _result(passing=1), tol)["agree"]
    assert not P.compare(_result(), _result(sum_hard_clashes=1), tol)["agree"]


def test_consensus_two_agreeing_then_a_liar():
    tol = P.tolerance_for("cover-score")
    good = _result()
    con = P.consensus([good, _result(max_coverage_A2=60.05)], tol)
    assert con["state"] == "agreed" and con["groups"] == 1

    split = P.consensus([good, _result(max_coverage_A2=900.0)], tol)
    assert split["state"] == "split"
    assert split["value"] is None, "a split must not report a winning value"

    third = P.consensus([good, _result(max_coverage_A2=900.0),
                         _result(max_coverage_A2=60.1)], tol)
    assert third["state"] == "majority"
    assert third["value"]["max_coverage_A2"] == 60.0
    assert len(third["disagreeing_indices"]) == 1


def test_campaign_tolerance_can_be_widened_but_not_invented():
    tol = P.tolerance_for("cover-score", {"max_coverage_A2": 5.0})
    assert tol["max_coverage_A2"] == 5.0
    assert tol["passing"] == 0.0
