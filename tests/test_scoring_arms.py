"""Tests for the second engine, desalting, and the confounder criteria.

These cover the rules the dq8-electrostatics campaign added. The three
confounder tests matter most: a scoring function that passes the old criteria
while tracking molecular size or formal charge is the exact failure the first
two campaigns did not catch, and these assertions are what stop a future
campaign from calling that a pass.
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import pytest
from rdkit import Chem

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from dq8screen.campaign import CampaignError  # noqa: E402
from dq8screen.dock import resolve_scoring  # noqa: E402
from dq8screen.ligands import desalt  # noqa: E402
from dq8screen.validate import (  # noqa: E402
    chemotype_report,
    confounder_report,
    evaluate,
)

ELECTRO = Path(__file__).resolve().parents[1] / "campaigns" / "dq8-electrostatics"


# ------------------------------------------------------- engine selection
def test_bare_scoring_name_means_vina():
    assert resolve_scoring("vinardo") == ("vina", "vinardo")


def test_engine_qualified_name_is_split():
    assert resolve_scoring("smina:ad4_scoring") == ("smina", "ad4_scoring")


def test_unknown_engine_is_refused():
    with pytest.raises(CampaignError, match="unknown docking engine"):
        resolve_scoring("gnina:cnn")


# --------------------------------------------------------------- desalting
def test_counter_ion_is_dropped_and_reported():
    # NSC 5062, methenamine allyl iodide: the cage is the ligand, the iodide
    # is not.
    mol = Chem.MolFromSmiles("C=CC[N+]12CN3CN(C1)CN(C3)C2.[I-]")
    kept, dropped = desalt(mol)
    assert dropped == ["[I-]"]
    assert kept.GetNumHeavyAtoms() == 13
    assert Chem.GetFormalCharge(kept) == 1


def test_single_fragment_input_is_untouched():
    """Every earlier campaign's SMILES is single-fragment and must not move."""
    mol = Chem.MolFromSmiles("C[C@](N)(Cc1ccc(O)c(O)c1)C(O)=O")
    kept, dropped = desalt(mol)
    assert dropped == []
    assert kept is mol


# ------------------------------------------------------------ confounders
def _row(ident, score, label, heavy, charge=0, chemotype="x"):
    return {"id": ident, "label": label, "chemotype": chemotype,
            "best_affinity_kcal_per_mol": score, "heavy_atoms": heavy,
            "formal_charge": charge}


def test_size_correlation_is_detected():
    rows = [_row(f"l{i}", -4.0 - i * 0.5, "decoy", 10 + i) for i in range(8)]
    assert confounder_report(rows, "best_affinity_kcal_per_mol")[
        "score_vs_heavy_atoms_r"] == -1.0


def test_charge_correlation_is_reported_only_when_every_charge_is_known():
    rows = [_row(f"l{i}", -5.0 - i, "decoy", 12, charge=i) for i in range(5)]
    assert "score_vs_formal_charge_r" in confounder_report(
        rows, "best_affinity_kcal_per_mol")
    rows[2]["formal_charge"] = None
    assert "score_vs_formal_charge_r" not in confounder_report(
        rows, "best_affinity_kcal_per_mol")


def test_a_size_sorter_fails_even_when_it_beats_the_inactives():
    """The dq8-scoring-comparison failure mode, as a regression test.

    The active outscores every labelled inactive and no decoy beats it, so the
    two original criteria pass. The ranking is still pure molecular size, and
    the verdict must be a failure.
    """
    rows = [_row("active", -9.0, "active", 30)]
    rows += [_row(f"d{i}", -8.0 + i * 0.5, "decoy", 28 - i * 2) for i in range(8)]
    rows += [_row("inactive", -4.0, "inactive", 20)]
    spec = {
        "scores": {"primary": "best_affinity_kcal_per_mol"},
        "pass_criteria": {
            "active_beats_all_labelled_inactives": True,
            "active_in_top_fraction_of_decoys": 0.25,
            "max_abs_size_correlation": 0.5,
        },
    }
    verdict = evaluate(rows, spec)
    assert verdict["checks"]["active_beats_all_labelled_inactives"]
    assert verdict["checks"]["active_in_top_fraction_of_decoys"]
    assert not verdict["checks"]["size_correlation_within_limit"]
    assert not verdict["passed"]


def test_every_active_must_beat_every_inactive():
    rows = [_row("a1", -9.0, "active", 20), _row("a2", -5.0, "active", 14),
            _row("i1", -6.0, "inactive", 18)]
    spec = {"scores": {"primary": "best_affinity_kcal_per_mol"},
            "pass_criteria": {"active_beats_all_labelled_inactives": True,
                              "active_in_top_fraction_of_decoys": 1.0,
                              "every_active_beats_every_labelled_inactive": True}}
    verdict = evaluate(rows, spec)
    # The best active clears the inactive, so the old criterion passes.
    assert verdict["checks"]["active_beats_all_labelled_inactives"]
    # The weaker active does not, so the new one fails.
    assert not verdict["checks"]["every_active_beats_every_labelled_inactive"]
    assert not verdict["passed"]


def test_chemotype_rank_fraction_runs_top_to_bottom():
    rows = [_row(f"l{i}", -9.0 + i, "decoy", 15,
                 chemotype="cage" if i in (0, 1) else "other")
            for i in range(5)]
    report = chemotype_report(rows, "cage")
    assert report["members_scored"] == 2
    assert report["best_rank"] == 1
    assert report["median_rank_fraction"] == 0.125


# ------------------------------------------ the published electrostatics run
@pytest.mark.skipif(
    not (ELECTRO / "published" / "validation.manifest.json").exists(),
    reason="dq8-electrostatics has not been run",
)
def test_published_electrostatics_record_is_a_clean_negative():
    pub = ELECTRO / "published"
    manifest = json.loads((pub / "validation.manifest.json").read_text())
    registration = json.loads((pub / "validation.registered.json").read_text())
    assert manifest["definition_sha256"] == registration["definition_sha256"]
    assert manifest["validation_id"] == registration["validation_id"]

    assert manifest["pockets_passing"] == [], (
        "a scoring arm now passes; the recommendation in ELECTROSTATICS.md "
        "needs rewriting, not the test relaxing"
    )
    assert len(manifest["verdicts"]) == 4
    for arm, verdict in manifest["verdicts"].items():
        assert not verdict["passed"], arm
        # TATD is the only nanomolar compound in the published work. If any
        # function ever puts it in the top half, that is the finding.
        assert verdict["chemotype"]["members_scored"] == 13, arm
