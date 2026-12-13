"""Tests for the alignment-learning mixture.

The planted-motif test is the one that matters. The campaign that uses this code
reports a negative result and explains it by sample size, so the code has to be
shown to work when the sample is large enough. Without that test the negative is
indistinguishable from a bug.
"""

from __future__ import annotations

import json
import random
import sys
from pathlib import Path

import numpy as np
import pytest
import yaml

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from dq8screen import align  # noqa: E402
from dq8screen.campaign import _canonical  # noqa: E402
from dq8screen.peptide import (  # noqa: E402
    AA,
    CORE,
    component_separation,
    fit_pssm,
    score_peptide,
    spearman,
)

CAMPAIGNS = Path(__file__).resolve().parents[1] / "campaigns"
MOTIF = "YKAVNDLWE"


def _synthetic(n: int, seed: int, motif: str = MOTIF, length: int = 15):
    """Peptides with the motif planted at a random register in random flanks."""
    rng = random.Random(seed)
    rows = []
    for i in range(n):
        if i % 2 == 0:
            offset = rng.randrange(length - CORE + 1)
            flank = [rng.choice(AA) for _ in range(length)]
            flank[offset:offset + CORE] = list(motif)
            rows.append(("".join(flank), 0.9))
        else:
            rows.append(("".join(rng.choice(AA) for _ in range(length)), 0.05))
    return rows


# ------------------------------------------------------------------ encoding
def test_windows_group_by_length_and_hold_residue_indices():
    groups = align.windows_by_length(["ACDEFGHIK", "ACDEFGHIKL", "ACDEFGHIKL"])
    assert [block.shape for _idxs, block in groups] == [(1, 1, 9), (2, 2, 9)]
    first = groups[0][1][0, 0]
    assert [AA[i] for i in first] == list("ACDEFGHIK")


def test_peptides_shorter_than_the_core_are_dropped():
    groups = align.windows_by_length(["ACDEF", "ACDEFGHIK"])
    assert sum(len(idxs) for idxs, _b in groups) == 1


def test_score_returns_one_value_per_peptide_in_order():
    rows = _synthetic(40, seed=1)
    mats, _ = align.fit(rows, k=1, sharpness=0.0, restarts=1, iterations=1,
                        seed=1)
    peptides = [p for p, _ in rows]
    scores = align.score(mats, peptides)
    assert len(scores) == len(peptides)
    assert align.score_one(mats, peptides[3]) == pytest.approx(scores[3])


# ------------------------------------------------- the limiting case, s = 0
def test_zero_sharpness_ranks_like_the_all_window_matrix():
    """s = 0 is the floor's estimator up to a per-peptide length factor.

    If this ever stops holding, the sweep no longer contains the previous model
    and the comparison with the floor is not a comparison of one assumption.
    """
    rows = _synthetic(400, seed=7)
    mats, _ = align.fit(rows, k=1, sharpness=0.0, restarts=1, iterations=20,
                        seed=7, smoothing=0.02)
    pssm = fit_pssm(rows)
    peptides = [p for p, _ in rows]
    mine = align.score(mats, peptides)
    theirs = [score_peptide(pssm, p) for p in peptides]
    assert spearman(mine, theirs) > 0.95


def test_zero_sharpness_is_a_fixed_point():
    rows = _synthetic(200, seed=3)
    one, _ = align.fit(rows, k=1, sharpness=0.0, restarts=1, iterations=1, seed=3)
    many, _ = align.fit(rows, k=1, sharpness=0.0, restarts=1, iterations=50, seed=3)
    assert np.allclose(one, many)


def test_zero_sharpness_ignores_the_seed():
    rows = _synthetic(200, seed=4)
    a, _ = align.fit(rows, k=1, sharpness=0.0, restarts=3, iterations=5, seed=1)
    b, _ = align.fit(rows, k=1, sharpness=0.0, restarts=3, iterations=5, seed=99)
    assert np.allclose(a, b)


# ------------------------------------------------------- does it work at all
def test_hard_assignment_recovers_a_planted_motif():
    """With enough peptides, learning the register finds the real core.

    This is the control for the campaign's negative result: the method works,
    so the failure on DQ8 is about how little clean data there is, not about
    this code being broken.
    """
    rows = _synthetic(3000, seed=11)
    mats, _ = align.fit(rows, k=1, sharpness=4.0, restarts=3, iterations=40,
                        seed=11, smoothing=0.02)
    recovered = "".join(AA[int(np.argmax(mats[0, i]))] for i in range(CORE))
    matches = sum(1 for a, b in zip(recovered, MOTIF) if a == b)
    assert matches >= 7, f"recovered {recovered}, planted {MOTIF}"


def test_averaging_over_registers_recovers_the_motif_less_well():
    """The same data, fitted without learning the register.

    Averaging every window blurs the motif across offsets, which is the cost
    the sharpness parameter trades against variance.
    """
    rows = _synthetic(3000, seed=11)
    blurred, _ = align.fit(rows, k=1, sharpness=0.0, restarts=1, iterations=5,
                           seed=11, smoothing=0.02)
    sharp, _ = align.fit(rows, k=1, sharpness=4.0, restarts=3, iterations=40,
                         seed=11, smoothing=0.02)

    def matches(mats):
        got = "".join(AA[int(np.argmax(mats[0, i]))] for i in range(CORE))
        return sum(1 for a, b in zip(got, MOTIF) if a == b)

    assert matches(sharp) > matches(blurred)


def test_hard_assignment_separates_two_planted_motifs():
    other = "WWGGPPCCM"
    rows = (_synthetic(1500, seed=21, motif=MOTIF)
            + _synthetic(1500, seed=22, motif=other))
    mats, _ = align.fit(rows, k=2, sharpness=4.0, restarts=4, iterations=40,
                        seed=21, smoothing=0.02)
    assert component_separation(mats) > 1.0


# ----------------------------------------------------------------- smoothing
def test_full_smoothing_erases_the_matrix():
    rows = _synthetic(100, seed=5)
    mats, _ = align.fit(rows, k=1, sharpness=0.0, restarts=1, iterations=1,
                        seed=5, smoothing=1.0)
    assert np.allclose(mats, 0.0)


def test_smoothing_shrinks_the_spread_of_the_matrix():
    rows = _synthetic(400, seed=6)
    light, _ = align.fit(rows, k=1, sharpness=0.0, restarts=1, iterations=1,
                         seed=6, smoothing=0.02)
    heavy, _ = align.fit(rows, k=1, sharpness=0.0, restarts=1, iterations=1,
                         seed=6, smoothing=0.3)
    assert float(np.abs(heavy).max()) < float(np.abs(light).max())


# --------------------------------------------------------------------- prior
def test_prior_weight_zero_is_the_prior_alone():
    rows = _synthetic(100, seed=8)
    prior = np.full((CORE, len(AA)), 0.0)
    prior[0, 0] = 3.0
    mats, _ = align.fit(rows, k=1, sharpness=0.0, restarts=1, iterations=1,
                        seed=8, prior=prior, prior_weight=0.0)
    assert np.allclose(mats[0], prior)


def test_prior_array_round_trips_a_matrix():
    rows = _synthetic(60, seed=9)
    pssm = fit_pssm(rows)
    arr = align.prior_array(pssm)
    assert arr.shape == (CORE, len(AA))
    assert arr[3][AA.index("K")] == pytest.approx(pssm[3]["K"])


def test_component_separation_is_zero_for_one_component():
    assert component_separation(np.zeros((1, CORE, len(AA)))) == 0.0


def test_fit_refuses_peptides_that_cannot_hold_a_core():
    with pytest.raises(ValueError):
        align.fit([("ACDEF", 0.5)], k=1, sharpness=0.0, restarts=1,
                  iterations=1, seed=1)


# -------------------------------------------------- the published record
def test_published_alignment_record_is_a_consistent_negative():
    root = CAMPAIGNS / "dq8-peptide-alignment"
    manifest_path = root / "published" / "manifest.json"
    if not manifest_path.exists():
        pytest.skip("campaign not run in this checkout")
    manifest = json.loads(manifest_path.read_text())
    registration = json.loads(
        (root / "published" / "campaign.registered.json").read_text())
    assert manifest["definition_sha256"] == registration["definition_sha256"]

    live = yaml.safe_load((root / "campaign.yaml").read_text())
    import hashlib

    digest = hashlib.sha256(_canonical(live).encode()).hexdigest()
    assert digest == registration["definition_sha256"], (
        "campaign.yaml has drifted from the published record")

    assert manifest["alignment_configuration"] is not None
    assert manifest["alignment_sweep_on_training_alleles"]
    # If a configuration ever passes, the write-up is what needs changing.
    assert not manifest["passed"], (
        "the alignment model now passes; rewrite RESULT.md, do not relax this")
