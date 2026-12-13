"""Tests that run in seconds: everything except the docking itself.

Docking is exercised by running the pilot campaign; these cover the rules that
protect the published record, which are the parts worth regressing.
"""

from __future__ import annotations

import json
import shutil
import sys
from pathlib import Path

import pytest
import yaml

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from dq8screen.campaign import Campaign, CampaignError  # noqa: E402
from dq8screen.publish import _consensus, shortlist  # noqa: E402

PILOT = Path(__file__).resolve().parents[1] / "campaigns" / "dq8-p1-pilot"


@pytest.fixture
def campaign(tmp_path: Path) -> Campaign:
    dest = tmp_path / "pilot"
    dest.mkdir()
    for name in ("campaign.yaml", "library.smi"):
        shutil.copy(PILOT / name, dest / name)
    return Campaign.load(dest)


# ------------------------------------------------------------ definition
def test_library_parses_and_is_unique(campaign: Campaign):
    ligands = campaign.ligands()
    assert len(ligands) == 24
    assert len({ident for ident, _ in ligands}) == 24


def test_work_units_cover_the_library_exactly(campaign: Campaign):
    units = campaign.work_units()
    flat = [lig for unit in units for lig in unit]
    assert flat == campaign.ligands()
    assert all(len(u) <= campaign.spec["work_units"]["ligands_per_unit"] for u in units)


def test_duplicate_identifier_is_rejected(campaign: Campaign):
    path = campaign.root / "library.smi"
    path.write_text(path.read_text() + "CCO\tmethyldopa\n")
    with pytest.raises(CampaignError, match="duplicate identifier"):
        campaign.ligands()


def test_missing_section_is_rejected(tmp_path: Path):
    bad = tmp_path / "bad"
    bad.mkdir()
    (bad / "campaign.yaml").write_text(yaml.safe_dump({"name": "x"}))
    with pytest.raises(CampaignError, match="missing sections"):
        Campaign.load(bad)


def test_shortlist_cutoff_must_be_a_number(campaign: Campaign):
    spec = yaml.safe_load((campaign.root / "campaign.yaml").read_text())
    spec["shortlist"]["cutoff"] = "whatever looks good"
    (campaign.root / "campaign.yaml").write_text(yaml.safe_dump(spec))
    with pytest.raises(CampaignError, match="cutoff must be a number"):
        Campaign.load(campaign.root)


# --------------------------------------------------------- append-only
def test_campaign_id_changes_when_the_definition_changes(campaign: Campaign):
    before = campaign.campaign_id
    spec = yaml.safe_load((campaign.root / "campaign.yaml").read_text())
    spec["method"]["exhaustiveness"] = 99
    (campaign.root / "campaign.yaml").write_text(yaml.safe_dump(spec))
    assert Campaign.load(campaign.root).campaign_id != before


def test_registration_refuses_a_silent_edit(campaign: Campaign):
    campaign.register()
    spec = yaml.safe_load((campaign.root / "campaign.yaml").read_text())
    spec["shortlist"]["cutoff"] = -4.0          # moving the goalposts
    (campaign.root / "campaign.yaml").write_text(yaml.safe_dump(spec))
    edited = Campaign.load(campaign.root)
    with pytest.raises(CampaignError, match="append-only"):
        edited.register()
    with pytest.raises(CampaignError, match="no longer matches"):
        edited.require_registered()


def test_running_before_registering_is_refused(campaign: Campaign):
    with pytest.raises(CampaignError, match="not registered"):
        campaign.require_registered()


def test_payload_hash_is_part_of_the_identity(campaign: Campaign):
    before = campaign.campaign_id
    spec = yaml.safe_load((campaign.root / "campaign.yaml").read_text())
    spec["method"]["payload_sha256"] = "0" * 64
    (campaign.root / "campaign.yaml").write_text(yaml.safe_dump(spec))
    assert Campaign.load(campaign.root).campaign_id != before


# ------------------------------------------------------------- results
def _row(ligand, score, client, status="ok", heavy=15):
    return {
        "ligand_id": ligand, "smiles": "CCO", "canonical_smiles": "CCO",
        "status": status, "best_affinity_kcal_per_mol": score,
        "heavy_atoms": heavy, "client_id": client,
    }


def test_consensus_averages_replicates_and_reports_spread():
    rows = [_row("a", -7.0, "x"), _row("a", -7.4, "y"), _row("b", -5.0, "x")]
    out = {c["ligand_id"]: c for c in _consensus(rows)}
    assert out["a"]["n_results"] == 2
    assert out["a"]["best_affinity_kcal_per_mol"] == pytest.approx(-7.2)
    assert out["a"]["spread_kcal_per_mol"] == pytest.approx(0.4)
    assert out["b"]["n_results"] == 1


def test_consensus_keeps_failures_as_rows():
    rows = [_row("a", None, "x", status="prep_failed")]
    out = _consensus(rows)
    assert out[0]["status"] == "prep_failed"
    assert out[0]["best_affinity_kcal_per_mol"] is None


def test_ligand_efficiency_normalises_for_size():
    rows = [_row("big", -8.0, "x", heavy=40), _row("small", -6.0, "x", heavy=12)]
    out = {c["ligand_id"]: c for c in _consensus(rows)}
    assert out["small"]["ligand_efficiency"] > out["big"]["ligand_efficiency"]


def test_shortlist_applies_the_declared_cutoff(campaign: Campaign):
    consensus = _consensus([
        _row("good", -7.0, "x"), _row("edge", -6.0, "x"),
        _row("weak", -5.0, "x"), _row("failed", None, "x", status="no_poses"),
    ])
    picks = [c["ligand_id"] for c in shortlist(campaign, consensus)]
    assert picks == ["good", "edge"]          # ranked, cutoff -6.0, failures excluded


def test_shortlist_respects_max_size(campaign: Campaign):
    spec = yaml.safe_load((campaign.root / "campaign.yaml").read_text())
    spec["shortlist"]["max_size"] = 2
    (campaign.root / "campaign.yaml").write_text(yaml.safe_dump(spec))
    c = Campaign.load(campaign.root)
    consensus = _consensus([_row(f"l{i}", -9.0 + i * 0.1, "x") for i in range(10)])
    assert len(shortlist(c, consensus)) == 2


# ------------------------------------------- the published pilot record
@pytest.mark.skipif(not (PILOT / "published" / "manifest.json").exists(),
                    reason="pilot has not been run")
def test_published_pilot_is_internally_consistent():
    pub = PILOT / "published"
    manifest = json.loads((pub / "manifest.json").read_text())
    registration = json.loads((pub / "campaign.registered.json").read_text())
    assert manifest["campaign_id"] == registration["campaign_id"]
    assert manifest["definition_sha256"] == registration["definition_sha256"]

    picks = json.loads((pub / "shortlist.json").read_text())
    assert len(picks) == manifest["counts"]["shortlisted"]
    cutoff = registration["definition"]["shortlist"]["cutoff"]
    assert all(c["best_affinity_kcal_per_mol"] <= cutoff for c in picks)

    live = Campaign.load(PILOT)
    assert live.digest() == registration["definition_sha256"], (
        "campaign.yaml has drifted from the published record"
    )
