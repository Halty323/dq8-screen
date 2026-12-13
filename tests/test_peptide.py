"""Tests for the peptide-competition model and its pre-registration.

The metric tests matter most. A silently wrong AUC or Spearman would turn a
negative result into a false positive, and the whole point of this project is
that the negatives are trustworthy.
"""

from __future__ import annotations

import json
import math
import sys
from pathlib import Path

import pytest
import yaml

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from dq8screen.campaign import CampaignError, _canonical  # noqa: E402
from dq8screen.peptide import (  # noqa: E402
    AA,
    CORE,
    auc,
    binder,
    blend,
    combine,
    fit_pssm,
    score_peptide,
    scrambles,
    spearman,
    to_target,
    transfer_weights,
)

CAMPAIGNS = Path(__file__).resolve().parents[1] / "campaigns"


# ----------------------------------------------------------------- labels
def test_target_scale_matches_the_iedb_convention():
    assert to_target(50000.0) == pytest.approx(0.0)
    assert to_target(1.0) == pytest.approx(1.0)
    assert to_target(500.0) == pytest.approx(1 - math.log(500) / math.log(50000))


def test_target_is_clipped_outside_the_range():
    assert to_target(1e9) == 0.0


def test_binder_threshold_is_500nm():
    assert binder(to_target(499.0))
    assert not binder(to_target(501.0))


# ----------------------------------------------------------------- metrics
def test_auc_is_one_when_every_binder_outranks_every_nonbinder():
    assert auc([3.0, 2.0, 1.0, 0.0], [True, True, False, False]) == 1.0


def test_auc_is_half_when_scores_are_tied():
    assert auc([1.0, 1.0, 1.0, 1.0], [True, False, True, False]) == 0.5


def test_auc_is_zero_when_the_ranking_is_inverted():
    assert auc([0.0, 1.0], [True, False]) == 0.0


def test_spearman_is_rank_based_not_value_based():
    xs = [1.0, 2.0, 3.0, 4.0]
    assert spearman(xs, [10.0, 20.0, 30.0, 40.0]) == pytest.approx(1.0)
    assert spearman(xs, [1.0, 100.0, 1000.0, 100000.0]) == pytest.approx(1.0)
    assert spearman(xs, [4.0, 3.0, 2.0, 1.0]) == pytest.approx(-1.0)


# ------------------------------------------------------------------- model
def test_pssm_prefers_the_residues_of_the_high_affinity_peptides():
    strong = "WWWWWWWWW"
    weak = "AAAAAAAAA"
    pssm = fit_pssm([(strong, 1.0), (weak, 0.0)])
    assert score_peptide(pssm, strong) > score_peptide(pssm, weak)


def test_scoring_takes_the_best_window_not_the_first():
    pssm = fit_pssm([("WWWWWWWWW", 1.0), ("AAAAAAAAA", 0.0)])
    # The good core sits at the end; a first-window scorer would miss it.
    assert score_peptide(pssm, "AAAAAAWWWWWWWWW") == pytest.approx(
        score_peptide(pssm, "WWWWWWWWW"))


def test_every_pssm_column_covers_every_residue():
    pssm = fit_pssm([("ACDEFGHIK", 0.5)])
    assert len(pssm) == CORE
    for column in pssm:
        assert set(column) == set(AA)


def test_transfer_weight_is_highest_for_the_most_similar_pseudosequence():
    target = "A" * 34
    weights = transfer_weights(
        target, {"same": "A" * 34, "different": "W" * 34}, temperature=0.1)
    assert weights["same"] > weights["different"]


def test_blend_is_a_weighted_mean_of_the_two_matrices():
    a = fit_pssm([("WWWWWWWWW", 1.0)])
    b = fit_pssm([("AAAAAAAAA", 1.0)])
    assert blend(a, b, 0.0)[0]["W"] == pytest.approx(a[0]["W"])
    assert blend(a, b, 1.0)[0]["W"] == pytest.approx(b[0]["W"])
    assert blend(a, b, 0.5)[0]["W"] == pytest.approx((a[0]["W"] + b[0]["W"]) / 2)


def test_combine_with_one_allele_returns_that_allele():
    a = fit_pssm([("WWWWWWWWW", 1.0), ("AAAAAAAAA", 0.0)])
    assert combine({"x": a}, {"x": 3.0})[0]["W"] == pytest.approx(a[0]["W"])


# ---------------------------------------------------------------- controls
def test_scrambles_preserve_composition_and_exclude_the_original():
    pep = "SHLVEALYLVCGERG"
    out = scrambles(pep, 50, seed=1)
    assert len(out) == len(set(out)) == 50
    assert pep not in out
    assert all(sorted(s) == sorted(pep) for s in out)


def test_scrambles_are_deterministic_for_a_given_seed():
    assert scrambles("SHLVEALYLVCGERG", 10, 7) == scrambles("SHLVEALYLVCGERG", 10, 7)


# -------------------------------------------------- the published records
@pytest.mark.parametrize("name,expect_blend", [
    ("dq8-peptide-competition", False),
    ("dq8-peptide-blend", True),
])
def test_published_peptide_records_are_consistent_negatives(name, expect_blend):
    root = CAMPAIGNS / name
    manifest_path = root / "published" / "manifest.json"
    if not manifest_path.exists():
        pytest.skip(f"{name} has not been run")
    manifest = json.loads(manifest_path.read_text())
    registration = json.loads(
        (root / "published" / "campaign.registered.json").read_text())

    assert manifest["definition_sha256"] == registration["definition_sha256"]
    assert manifest["campaign_id"] == registration["campaign_id"]

    spec = yaml.safe_load((root / "campaign.yaml").read_text())
    import hashlib
    live = hashlib.sha256(_canonical(spec).encode()).hexdigest()
    assert live == registration["definition_sha256"], (
        "campaign.yaml has drifted from the published record"
    )

    # The target allele must never be among the training alleles.
    assert spec["data"]["target_allele"] in spec["data"]["excluded_alleles"]
    assert (manifest["in_allele_blend_weight"] is not None) == expect_blend
    if not expect_blend:
        assert manifest["target_allele_peptides_used_in_training"] == 0

    assert not manifest["passed"], (
        "this campaign now passes; the RESULT.md needs rewriting, not the test "
        "relaxing"
    )
    # The control is the one thing that did work, in both runs.
    assert manifest["positive_control"]["rank_fraction"] <= 0.25


def test_a_registered_peptide_campaign_cannot_be_edited(tmp_path):
    from dq8screen import peptide

    root = tmp_path / "c"
    (root / "published").mkdir(parents=True)
    (root / "campaign.yaml").write_text(yaml.safe_dump({"name": "x", "data": {}}))
    (root / "published" / "campaign.registered.json").write_text(
        json.dumps({"campaign_id": "x-000000000000",
                    "definition_sha256": "0" * 64, "definition": {}}))
    with pytest.raises(CampaignError, match="changed after registration"):
        peptide.run(root)
