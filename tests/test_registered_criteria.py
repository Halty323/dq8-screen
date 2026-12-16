"""Every registered criterion must have code behind it. Checked, not trusted.

THIS FILE EXISTS BECAUSE THE SAME FAULT WAS FOUND TWICE.

Campaign 4's dress rehearsal found that three criteria written into its hashed
campaign file - ipTM, the interface PAE and "the predicted complex must itself
clear geometry" - had NO CODE BEHIND THEM. The score_folds row carried ipTM and
interface PAE as columns and nothing ever compared them with their thresholds.
Then the real run found a fourth: one of the four registered confounder limits,
r(specificity, total buried area), was also uncomputed. In that case the limit
passed once implemented, so no verdict changed; it could as easily have gone
the other way.

A criterion written into a hashed campaign file is not a criterion until
something compares a number with it. These tests are that check, applied to the
campaign files themselves rather than to a reviewer's memory: each registered
key must appear in the map below against the function that applies it, and the
map must have no entries for keys the campaign does not register. Adding a
criterion to a campaign file and forgetting the code now fails here.
"""

from __future__ import annotations

import sys
from pathlib import Path

import pytest
import yaml

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "scripts"))

import fold_controls as FC  # noqa: E402

from dq8screen import design as D  # noqa: E402
from dq8screen import fold as FO  # noqa: E402
from dq8screen import msa as M  # noqa: E402

COMPLEX_CAMPAIGN = ROOT / "campaigns" / "dq8-binder-complex" / "campaign.yaml"
FOLD_CAMPAIGN = ROOT / "campaigns" / "dq8-binder-fold" / "campaign.yaml"

# key in pass_criteria -> (module, source text that must apply it)
APPLIED_BY = {
    "min_coverage_A2": (D, 'crit["min_coverage_A2"]'),
    "min_specificity": (D, 'crit["min_specificity"]'),
    "max_hard_clashes": (D, 'crit["max_hard_clashes"]'),
    "max_self_consistency_rmsd_A": (FO, 'crit["max_self_consistency_rmsd_A"]'),
    "min_overall_plddt": (FO, 'crit["min_overall_plddt"]'),
    "min_iptm": (FO, 'crit["min_iptm"]'),
    "max_interface_pae_A": (FO, 'crit["max_interface_pae_A"]'),
    "predicted_complex_must_clear_geometry": (
        FO, 'row["predicted_complex_clears_geometry"]'),
    "max_target_frame_rmsd_A": (FC, '"max_target_frame_rmsd_A"'),
    "max_abs_confounder_correlation": (
        D, 'crit["max_abs_confounder_correlation"]'),
}

# A note is prose for the reader, not a threshold, and has nothing to apply.
NOTES = {"plddt_scale_note", "interface_pae_note", "expected_passing_note",
         "confounders"}

HYPOTHESIS_CODE = {
    "H1_shorter_binders_spill_less": (D, "H1_shorter_binders_spill_less"),
    "H2_shorter_binders_cover_less": (D, "H2_shorter_binders_cover_less"),
    "H3_alignments_make_the_target_interpretable": (
        FC, "H3_alignments_make_the_target_interpretable"),
    "H4_most_complexes_are_not_confident": (
        FO, "H4_most_complexes_are_not_confident"),
}

CONTROL_CODE = {
    "known_answer_scorer": (ROOT / "scripts" / "known_answer_check.py",
                           "publish=False"),
    "fold_target_interpretability": (ROOT / "scripts" / "fold_controls.py",
                                     "UNINTERPRETABLE"),
    "msa_delivery": (ROOT / "scripts" / "fold_controls.py",
                     "MIN_DELIVERY_RMSD_A"),
    "fold_leak": (ROOT / "tests" / "test_fold.py",
                  "test_the_fold_input_carries_no_coordinates"),
    "scramble_decoy_monomer": (ROOT / "src" / "dq8screen" / "fold.py",
                               'mode == "scramble"'),
    "scramble_decoy_complex": (ROOT / "src" / "dq8screen" / "fold.py",
                               "scramble_complex"),
    "random_pose_null_conjunction": (ROOT / "scripts" / "null_conjunction.py",
                                     "clearing_both"),
}


def _source(module) -> str:
    return Path(module.__file__).read_text()


@pytest.fixture(scope="module")
def spec() -> dict:
    return yaml.safe_load(COMPLEX_CAMPAIGN.read_text())


def test_every_registered_pass_criterion_is_applied_somewhere(spec):
    for key in spec["pass_criteria"]:
        if key in NOTES:
            continue
        assert key in APPLIED_BY, (
            f"{key} is registered in {COMPLEX_CAMPAIGN.name} and nothing in "
            "this map applies it. Either write the code or take the criterion "
            "out of the campaign - a criterion with no code is not a criterion.")
        module, needle = APPLIED_BY[key]
        assert needle in _source(module), (
            f"{key} is mapped to {module.__name__}, which no longer contains "
            f"{needle!r}")


def test_the_map_has_no_entries_the_campaign_does_not_register(spec):
    """The other direction: a stale entry would hide a criterion that went."""
    registered = set(spec["pass_criteria"])
    stale = set(APPLIED_BY) - registered
    assert not stale, f"mapped but not registered: {sorted(stale)}"


def test_every_registered_confounder_is_computed(spec):
    """The fault the real run exposed: one of four limits had no code."""
    computed = _source(D) + _source(FO)
    for confounder in spec["pass_criteria"]["confounders"]:
        assert confounder in {
            "r(coverage, binder length)",
            "r(self-consistency RMSD, binder length)",
            "r(overall pLDDT, binder length)",
            "r(specificity, total buried area)",
        }, f"unrecognised confounder {confounder!r}: no code computes it"
    assert "r_coverage_vs_binder_residues" in computed
    assert "r_rmsd_vs_binder_residues" in computed
    assert "r_plddt_vs_binder_residues" in computed
    assert "r_specificity_vs_total_buried_A2" in computed


def test_every_registered_hypothesis_has_code(spec):
    for name in spec["hypotheses"]:
        assert name in HYPOTHESIS_CODE, (
            f"{name} is registered and nothing tests it")
        module, needle = HYPOTHESIS_CODE[name]
        assert needle in _source(module), (
            f"{name} is mapped to {module.__name__}, which no longer mentions "
            f"{needle!r}")


def test_every_registered_control_has_code(spec):
    for name in spec["controls"]:
        assert name in CONTROL_CODE, (
            f"control {name} is registered and nothing runs it")
        path, needle = CONTROL_CODE[name]
        assert needle in path.read_text(), (
            f"control {name} is mapped to {path.name}, which no longer "
            f"contains {needle!r}")


def test_the_registered_msa_depths_are_checked(spec):
    """An alignment one column out gives every residue its neighbour's profile
    with no error raised, so the registered depths have to be enforced."""
    assert spec["fold"]["msa"]["registered_depths"]
    assert "matches_registered_depths" in _source(M)
    assert "registered_depths" in _source(M)


def test_the_complex_slate_rule_is_implemented(spec):
    slate = spec["fold"]["complex_slate"]
    assert {"best", "random", "survivors", "ranking"} <= set(slate)
    source = _source(FO)
    for needle in ('slate_spec["best"]', 'slate_spec["random"]',
                   '"survivors": survivor_rows'):
        assert needle in source, needle


def test_the_budget_cut_order_is_implemented(spec):
    """The registered order: best first, then random, never a survivor."""
    assert "compute_budget_minutes" in spec["fold"]
    assert "best slate is cut first" in _source(FO)
    assert "NOT RUN" in _source(FO)


def test_the_plddt_scale_is_still_on_zero_to_one(spec):
    """A threshold written as 80 would reject every design ever produced."""
    assert spec["pass_criteria"]["min_overall_plddt"] <= 1.0
    assert "0-1" in spec["pass_criteria"]["plddt_scale_note"]


def test_templates_stay_off(spec):
    assert spec["fold"]["template_selection"].strip().startswith("null")
    assert "coordinate" in spec["controls"]["fold_leak"]


def test_the_binder_is_registered_to_get_no_alignment(spec):
    """The one thing that would quietly destroy the self-consistency arm."""
    assert "None" in spec["fold"]["msa"]["binder"]
    assert "no homologs" in spec["fold"]["msa"]["binder"]


def test_campaign_four_still_declares_its_own_controls():
    """Campaign 4's file is append-only and must not have drifted."""
    spec = yaml.safe_load(FOLD_CAMPAIGN.read_text())
    for required in ("known_answer_scorer", "fold_target_interpretability",
                     "fold_leak", "scramble_decoy"):
        assert required in spec["controls"], required
