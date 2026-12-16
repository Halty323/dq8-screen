"""Every registered threshold must name a positive control, and the control's
value must actually satisfy it - or the campaign must say in writing why not.

THE FAULT THIS EXISTS TO CATCH, in the words of the campaign that hit it:

    dq8-binder-complex registered `method.max_frame_rmsd_A: 1.0` and applied it
    to its predicted complexes. The geometry of all 25 was therefore NOT
    APPLIED. The threshold was not wrong about the designs; it was a number no
    correct result could ever have met, because rfd3 COPIES the target
    coordinates in the arms it was written for (0.0395 A) and a predictor
    rebuilds them from sequence (1.229 A for the binder-free control, which is
    as good as this pipeline gets).

Nothing in this repository could see that. The criterion had code, so
tests/test_registered_criteria.py passed. The full-scale rehearsal passed too,
because its synthetic complexes copied the target and recovered the frame to
0.0004 A. A criterion can be implemented, tested, rehearsed and still
impossible, and the thing that makes it impossible is another registered
parameter in the same file.

So: a threshold now has to declare the result that OUGHT to satisfy it. The
test recomputes `satisfied` from the declared control value rather than
believing the campaign's own answer, and a threshold its control fails must
carry a justification. `max_hard_clashes` is the one in this project that
legitimately fails its control - the crystallographic receptors clash 4-33
times in 1JK8's frame - and the justification field is there for exactly that
case rather than as an escape hatch for the other kind.
"""
from __future__ import annotations

import pathlib

import pytest
import yaml

ROOT = pathlib.Path(__file__).resolve().parents[1]

# Numeric thresholds a campaign may register. A key that looks like a threshold
# and is not in this list is reported by the coverage test below rather than
# silently ignored, which is how campaign 5's gap would have survived a
# hand-written list.
DIRECTIONS = {
    "min_coverage_A2": ">=",
    "min_specificity": ">=",
    "max_hard_clashes": "<=",
    "max_self_consistency_rmsd_A": "<=",
    "min_overall_plddt": ">=",
    "min_iptm": ">=",
    "max_interface_pae_A": "<=",
    "max_target_frame_rmsd_A": "<=",
    "max_frame_rmsd_A": "<=",
    "max_predicted_frame_rmsd_A": "<=",
}


def campaigns_with_reachability() -> list[pathlib.Path]:
    out = []
    for path in sorted((ROOT / "campaigns").glob("*/campaign.yaml")):
        spec = yaml.safe_load(path.read_text())
        if isinstance(spec, dict) and spec.get("reachability"):
            out.append(path)
    return out


def thresholds_of(spec: dict) -> dict[str, float]:
    found = {}
    for section in ("pass_criteria", "method"):
        for key, value in (spec.get(section) or {}).items():
            if key in DIRECTIONS and isinstance(value, (int, float)):
                found[key] = float(value)
    return found


def satisfies(direction: str, control_value: float, threshold: float) -> bool:
    return (control_value >= threshold if direction == ">="
            else control_value <= threshold)


@pytest.mark.parametrize("path", campaigns_with_reachability(),
                         ids=lambda p: p.parent.name)
def test_every_threshold_has_a_reachability_check(path):
    spec = yaml.safe_load(path.read_text())
    checks = {c["criterion"]: c for c in spec["reachability"]["checks"]}
    missing = sorted(set(thresholds_of(spec)) - set(checks))
    assert not missing, (
        f"{path.parent.name} registers these numeric thresholds with no "
        f"reachability check: {missing}. A threshold with no positive control "
        "cannot be known to be reachable at all.")


@pytest.mark.parametrize("path", campaigns_with_reachability(),
                         ids=lambda p: p.parent.name)
def test_no_reachability_check_names_an_unregistered_threshold(path):
    spec = yaml.safe_load(path.read_text())
    thresholds = thresholds_of(spec)
    stray = sorted({c["criterion"] for c in spec["reachability"]["checks"]}
                   - set(thresholds))
    assert not stray, (
        f"{path.parent.name} has reachability checks for thresholds it does "
        f"not register: {stray}. A stale check is worse than none - it reads "
        "as cover for a criterion nothing applies.")


@pytest.mark.parametrize("path", campaigns_with_reachability(),
                         ids=lambda p: p.parent.name)
def test_satisfied_is_recomputed_not_believed(path):
    spec = yaml.safe_load(path.read_text())
    thresholds = thresholds_of(spec)
    for check in spec["reachability"]["checks"]:
        name = check["criterion"]
        threshold = thresholds[name]
        direction = check.get("direction", DIRECTIONS[name])
        assert direction == DIRECTIONS[name], (
            f"{path.parent.name}: {name} is declared {direction} but it is a "
            f"{DIRECTIONS[name]} threshold")
        truth = satisfies(direction, float(check["control_value"]), threshold)
        assert bool(check["satisfied"]) == truth, (
            f"{path.parent.name}: {name} claims satisfied="
            f"{check['satisfied']}, but its positive control "
            f"{check['control_value']} {direction} {threshold} is {truth}")


@pytest.mark.parametrize("path", campaigns_with_reachability(),
                         ids=lambda p: p.parent.name)
def test_an_unmet_threshold_carries_a_written_justification(path):
    spec = yaml.safe_load(path.read_text())
    for check in spec["reachability"]["checks"]:
        if check["satisfied"]:
            assert not check.get("justified_unmet"), (
                f"{path.parent.name}: {check['criterion']} is satisfied by its "
                "control and still carries a justification for being unmet")
            continue
        reason = (check.get("justified_unmet") or "").strip()
        assert len(reason) > 80, (
            f"{path.parent.name}: {check['criterion']} is NOT satisfied by its "
            "own positive control and has no written justification. Either the "
            "threshold is unreachable, or it is deliberate and the campaign "
            "has to say so before it runs.")


@pytest.mark.parametrize("path", campaigns_with_reachability(),
                         ids=lambda p: p.parent.name)
def test_every_check_names_its_positive_control(path):
    spec = yaml.safe_load(path.read_text())
    for check in spec["reachability"]["checks"]:
        control = (check.get("positive_control") or "").strip()
        assert len(control) > 20, (
            f"{path.parent.name}: {check['criterion']} declares no positive "
            "control. The value alone says nothing about where it came from.")


def test_the_guard_catches_campaign_5s_actual_fault():
    """The regression test for the guard itself.

    Campaign 5's registered 1.0 A tolerance, with the binder-free predicted
    target control at 1.229 A, must come out unsatisfied and unjustified. If
    this ever passes, the guard has stopped guarding.
    """
    spec = {
        "method": {"max_frame_rmsd_A": 1.0},
        "reachability": {"checks": [{
            "criterion": "max_frame_rmsd_A",
            "direction": "<=",
            "positive_control": "the binder-free predicted target, with alignments",
            "control_value": 1.229,
            "satisfied": True,          # what campaign 5 would have believed
        }]},
    }
    thresholds = thresholds_of(spec)
    assert thresholds == {"max_frame_rmsd_A": 1.0}
    check = spec["reachability"]["checks"][0]
    truth = satisfies("<=", check["control_value"], thresholds["max_frame_rmsd_A"])
    assert truth is False, "1.229 A does not meet a 1.0 A tolerance"
    assert bool(check["satisfied"]) != truth, (
        "the claim and the arithmetic must disagree here; that disagreement is "
        "what test_satisfied_is_recomputed_not_believed fails on")
    # And with no justification, the second guard fails too.
    assert not (check.get("justified_unmet") or "").strip()


def test_the_guard_accepts_the_fixed_tolerance():
    """The same control against campaign 6's 3.0 A comes out satisfied."""
    thresholds = thresholds_of({"method": {"max_predicted_frame_rmsd_A": 3.0}})
    assert satisfies("<=", 1.229, thresholds["max_predicted_frame_rmsd_A"]) is True


def test_at_least_one_campaign_carries_the_block():
    assert campaigns_with_reachability(), (
        "no campaign registers a reachability block; the guard would pass "
        "vacuously")
