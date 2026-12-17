"""Preparing a design run, and mapping what comes back into the frame.

The mapping tests carry the weight here. The design step runs on a machine
this repository never sees, on a tool that relabels chains, and the result is
fed straight into a scoring function whose thresholds were calibrated on a
different structure. If the mapping silently picked the wrong chains or
quietly tolerated a displaced target, every score downstream would be wrong
and would still look entirely plausible. So the refusals are tested as
carefully as the successes.
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import pytest
import yaml

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
sys.path.insert(0, str(Path(__file__).resolve().parent))

from dq8screen import design as D  # noqa: E402
from dq8screen import structure as S  # noqa: E402
from test_structure import atom  # noqa: E402


def _pdb(lines: list[str]) -> str:
    return "\n".join(lines) + "\nEND\n"


# A small two-chain "target" plus a "binder", enough to exercise the mapping.
TARGET_SEQ = "ACDEFGHIKLMNPQRSTVWY" * 3  # 60 residues, no repeats within 20
AA1_3 = {"A": "ALA", "C": "CYS", "D": "ASP", "E": "GLU", "F": "PHE", "G": "GLY",
         "H": "HIS", "I": "ILE", "K": "LYS", "L": "LEU", "M": "MET", "N": "ASN",
         "P": "PRO", "Q": "GLN", "R": "ARG", "S": "SER", "T": "THR", "V": "VAL",
         "W": "TRP", "Y": "TYR"}


def _chain(chain: str, seq: str, origin=(0.0, 0.0, 0.0), start: int = 1,
           serial: int = 1) -> list[str]:
    out = []
    for i, aa in enumerate(seq):
        x = origin[0] + i * 3.8
        out.append(atom(serial + i, "CA", AA1_3[aa], chain, start + i,
                        x, origin[1], origin[2]))
    return out


def _reference() -> list[S.Residue]:
    return S.parse_pdb(_pdb(
        _chain("A", TARGET_SEQ, (0, 0, 0), serial=1)
        + _chain("B", TARGET_SEQ, (0, 10, 0), start=1, serial=200)))


def _design(rot=None, shift=None, binder_chain="X", binder_len=12,
            target_chains=("C", "D")) -> list[S.Residue]:
    """A design output: relabelled target chains plus a binder chain."""
    lines = (_chain(target_chains[0], TARGET_SEQ, (0, 0, 0), serial=1)
             + _chain(target_chains[1], TARGET_SEQ, (0, 10, 0), serial=200)
             + _chain(binder_chain, TARGET_SEQ[:binder_len], (0, 5, 6),
                      serial=400))
    res = S.parse_pdb(_pdb(lines))
    if rot is None and shift is None:
        return res
    rot = np.eye(3) if rot is None else rot
    shift = np.zeros(3) if shift is None else shift
    return S.apply_transform(res, rot, shift)


# ---------------------------------------------------------------- mapping

def test_mapping_ignores_chain_letters_and_finds_the_binder():
    ref = _reference()
    out = D.map_design(_design(), ref, min_match=10)
    assert out["binder_chains"] == ["X"]
    assert out["binder_residues"] == 12
    assert out["target_chain_map"] == {"C": "A", "D": "B"}
    assert out["rmsd_A"] == pytest.approx(0.0, abs=1e-6)


def test_a_rigidly_moved_design_is_brought_back_to_the_frame():
    """The real reason the transform is applied at all.

    A design output that has been rotated and translated as a whole must score
    identically to one that has not, because it is the same complex.
    """
    ref = _reference()
    ang = 0.9
    rot = np.array([[np.cos(ang), -np.sin(ang), 0],
                    [np.sin(ang), np.cos(ang), 0], [0, 0, 1]])
    moved = D.map_design(_design(rot=rot, shift=np.array([17.0, -4.0, 9.0])),
                         ref, min_match=10)
    still = D.map_design(_design(), ref, min_match=10)
    assert moved["rmsd_A"] == pytest.approx(0.0, abs=1e-6)
    a = np.concatenate([r.coords for r in moved["binder"]])
    b = np.concatenate([r.coords for r in still["binder"]])
    assert np.allclose(a, b, atol=1e-6)


def test_a_distorted_target_is_refused_rather_than_scored():
    """The check that matters most.

    If the returned target is not the structure the thresholds were calibrated
    on, the honest answer is no answer. A scored-anyway design would look
    perfectly normal in the output table.
    """
    ref = _reference()
    bad = _design()
    # Bend the target: displace half of one chain by 6 A.
    wrecked = []
    for i, r in enumerate(bad):
        if r.chain == "C" and i % 2 == 0:
            wrecked.append(S.Residue(r.chain, r.resid, r.name, r.letter,
                                     r.atom_names, r.elements,
                                     r.coords + np.array([0.0, 0.0, 6.0])))
        else:
            wrecked.append(r)
    with pytest.raises(D.DesignError, match="RMSD"):
        D.map_design(wrecked, ref, min_match=10, max_rmsd_A=1.0)


def test_a_design_with_no_binder_is_refused():
    ref = _reference()
    target_only = S.parse_pdb(_pdb(
        _chain("C", TARGET_SEQ, (0, 0, 0), serial=1)
        + _chain("D", TARGET_SEQ, (0, 10, 0), serial=200)))
    with pytest.raises(D.DesignError, match="no binder"):
        D.map_design(target_only, ref, min_match=10)


def test_a_structure_unrelated_to_the_target_is_refused():
    ref = _reference()
    stranger = S.parse_pdb(_pdb(_chain("Z", "GGGGGGGGGGGGGGGGGGGG", serial=1)))
    with pytest.raises(D.DesignError):
        D.map_design(stranger, ref, min_match=10)


def test_two_design_chains_are_both_treated_as_binder():
    ref = _reference()
    lines = (_chain("C", TARGET_SEQ, (0, 0, 0), serial=1)
             + _chain("D", TARGET_SEQ, (0, 10, 0), serial=200)
             + _chain("X", TARGET_SEQ[:9], (0, 5, 6), serial=400)
             + _chain("Y", TARGET_SEQ[:8], (0, 5, 12), serial=500))
    out = D.map_design(S.parse_pdb(_pdb(lines)), ref, min_match=10)
    assert out["binder_chains"] == ["X", "Y"]
    assert out["binder_residues"] == 17


def test_a_long_chain_cannot_claim_a_short_one_by_coincidence():
    """Regression test for a bug that produced confident wrong numbers.

    A global alignment of a long chain against a short one returns matches by
    chance - a 431-residue T cell receptor chain matched all 14 residues of the
    insulin peptide, a perfect score against the reference, and tied with the
    real peptide. It then claimed that chain and displaced the real one, and
    the design was either refused for a nonsense reason or scored wrongly.

    The fix requires the matched region to cover most of BOTH chains. Here a
    120-residue decoy is offered a 14-residue reference chain it has no real
    relationship to, and must not take it.
    """
    ref = S.parse_pdb(_pdb(
        _chain("A", TARGET_SEQ, (0, 0, 0), serial=1)
        + _chain("B", TARGET_SEQ[:14], (0, 10, 0), serial=300)))
    # The binder is long and contains the short chain's sequence inside it.
    long_binder = TARGET_SEQ[:14] + TARGET_SEQ * 2
    des = S.parse_pdb(_pdb(
        _chain("C", TARGET_SEQ, (0, 0, 0), serial=1)
        + _chain("Z", long_binder, (0, 5, 6), serial=300)
        + _chain("D", TARGET_SEQ[:14], (0, 10, 0), serial=900)))
    out = D.map_design(des, ref, min_match=10)
    assert out["target_chain_map"] == {"C": "A", "D": "B"}
    assert out["binder_chains"] == ["Z"]
    assert out["rmsd_A"] == pytest.approx(0.0, abs=1e-6)


def test_identity_must_cover_the_design_chain_too():
    ref = S.parse_pdb(_pdb(_chain("A", TARGET_SEQ[:14], serial=1)))
    sprawling = S.parse_pdb(_pdb(_chain("Z", TARGET_SEQ[:14] + TARGET_SEQ * 3,
                                        serial=1)))
    # Matches 14/14 of the reference but only 14/74 of itself: not the target.
    with pytest.raises(D.DesignError):
        D.map_design(sprawling, ref, min_match=10)


def test_each_reference_chain_is_claimed_at_most_once():
    """Two identical target chains must not both map onto the same reference
    chain, which would leave the other unmatched and halve the correspondences."""
    ref = _reference()
    out = D.map_design(_design(), ref, min_match=10)
    assert sorted(out["target_chain_map"].values()) == ["A", "B"]
    assert out["target_correspondences"] == 120  # both chains, all residues


# ------------------------------------------------------------- preparation

def _spec(tmp_path: Path, footprint_id="fp-123456789abc") -> Path:
    root = tmp_path / "camp"
    root.mkdir()
    fp = tmp_path / "fp.json"
    fp.write_text(json.dumps({
        "frame": "1JK8", "campaign_id": footprint_id,
        "residues": ["A/5/GLU", "C/2/VAL"], "free_sasa_A2": 100.0}))
    spec = {
        "name": "toy-pilot",
        "question": "q",
        "inherits": {"footprint_file": str(fp),
                     "footprint_campaign_id": "fp-123456789abc"},
        "reference": {"pdb_id": "1JK8", "alpha_chain": "A", "beta_chain": "B",
                      "peptide_chain": "C",
                      "groove_domains": {"alpha1": [1, 84], "beta1": [1, 95]}},
        "design": {"binder_length_range": [85, 115]},
        "method": {"probe_radius_A": 1.4, "sasa_points_per_atom": 64,
                   "clash_distance_A": 2.2, "max_frame_rmsd_A": 1.0},
        "pass_criteria": {"min_coverage_A2": 867.7, "min_specificity": 0.973,
                          "max_hard_clashes": 0,
                          "max_abs_confounder_correlation": 0.5},
    }
    (root / "campaign.yaml").write_text(yaml.safe_dump(spec))
    return root / "campaign.yaml"


def test_prepare_refuses_a_footprint_from_a_different_campaign(tmp_path):
    spec_path = _spec(tmp_path)
    spec = yaml.safe_load(spec_path.read_text())
    spec["inherits"]["footprint_campaign_id"] = "fp-somethingelse"
    spec_path.write_text(yaml.safe_dump(spec))
    with pytest.raises(D.DesignError, match="pinned"):
        D.prepare(spec_path)


def test_prepare_refuses_an_edited_campaign(tmp_path):
    spec_path = _spec(tmp_path)
    published = spec_path.parent / "published"
    published.mkdir()
    (published / "campaign.registered.json").write_text(json.dumps(
        {"campaign_id": "toy-pilot-000000000000",
         "definition_sha256": "0" * 64, "definition": {}}))
    with pytest.raises(D.DesignError, match="append-only"):
        D.prepare(spec_path)


def test_contig_segments_match_the_renumbered_target():
    """`prepare` writes the target renumbered from 1, so the contig counts
    residues rather than quoting the reference's own numbering. A contig in
    1JK8's numbering would name residues the file does not contain."""
    res = S.parse_pdb(_pdb(_chain("A", "ACDEF", start=7)))
    assert D._contig_segment("A", res) == "A1-5"


def test_score_designs_refuses_before_registration(tmp_path):
    spec_path = _spec(tmp_path)
    (tmp_path / "designs").mkdir()
    with pytest.raises(D.DesignError, match="not registered"):
        D.score_designs(spec_path, tmp_path / "designs")


def test_prepared_target_has_no_insertion_codes(tmp_path):
    """RFdiffusion3 tokenises one residue per residue number and asserts it.
    1JK8 numbers two residues A9 and A9A; left in, the run dies inside a
    DataLoader worker with "Mismatch in number of residues: expected 1, got 2"
    after the model is loaded and the GPU is billing."""
    chain = _chain("A", "ACD", start=8)
    # third residue carries an insertion code, as A9A does in 1JK8
    lines = []
    for line in chain:
        if line[22:27].strip() == "10":
            line = line[:22] + "   9A" + line[27:]
        lines.append(line)
    res = S.parse_pdb(_pdb(lines))
    assert [r.resid for r in res] == ["8", "9", "9A"]

    out = D._renumbered_target({"A": res}, _pdb(lines))
    assert out["mapping"] == {"A": {"8": 1, "9": 2, "9A": 3}}

    # Only the residue-number field may change: everything on either side of
    # it, the coordinates above all, must survive byte for byte.
    before = [ln for ln in lines if ln.startswith("ATOM")]
    after = [ln for ln in out["text"].splitlines() if ln.startswith("ATOM")]
    assert len(after) == len(before)
    for old_line, new_line in zip(before, after):
        assert new_line[26] == " ", new_line
        assert new_line[:22] == old_line[:22]
        assert new_line[27:] == old_line[27:]

    again = S.parse_pdb(out["text"])
    assert [r.resid for r in again] == ["1", "2", "3"]
    assert S.sequence(again) == S.sequence(res)


# ------------------------------------- a control must not overwrite results
# known_answer_check.py scores ONE spiked receptor through score_designs. With
# publishing on, that single row replaced the campaign's published/designs.json
# and designs.csv - and for the pilot those two files are the only surviving
# record of a run on rented hardware that cannot be reproduced, because no seed
# was registered. Nothing raised; the files were simply the control's.


def _local_spec(tmp_path: Path) -> Path:
    """A registered campaign with a local reference, so nothing is fetched."""
    structures = tmp_path / "structures"
    structures.mkdir(exist_ok=True)
    (structures / "TST.pdb").write_text(_pdb(
        _chain("A", TARGET_SEQ, (0, 0, 0), serial=1)
        + _chain("B", TARGET_SEQ, (0, 10, 0), serial=200)
        + _chain("C", TARGET_SEQ[:14], (0, 20, 0), serial=400)))
    fp = tmp_path / "fp.json"
    fp.write_text(json.dumps({"frame": "TST", "campaign_id": "fp-123456789abc",
                              "residues": ["A/1/ALA", "A/2/CYS", "A/3/ASP"]}))
    spec = {
        "name": "toy-publish",
        "inherits": {"footprint_file": str(fp),
                     "footprint_campaign_id": "fp-123456789abc"},
        "reference": {"pdb_id": "TST", "alpha_chain": "A", "beta_chain": "B",
                      "peptide_chain": "C",
                      "groove_domains": {"alpha1": [1, 60], "beta1": [1, 60]}},
        "design": {"binder_length_range": [10, 20]},
        "method": {"probe_radius_A": 1.4, "sasa_points_per_atom": 32,
                   "clash_distance_A": 2.2, "max_frame_rmsd_A": 1.0},
        "pass_criteria": {"min_coverage_A2": 867.7, "min_specificity": 0.973,
                          "max_hard_clashes": 0,
                          "max_abs_confounder_correlation": 0.5},
    }
    root = tmp_path / "camp"
    root.mkdir(exist_ok=True)
    (root / "campaign.yaml").write_text(yaml.safe_dump(spec, sort_keys=True))
    from dq8screen import footprint as F
    digest = __import__("hashlib").sha256(F._canonical(spec).encode()).hexdigest()
    published = root / "published"
    published.mkdir(exist_ok=True)
    (published / "campaign.registered.json").write_text(json.dumps({
        "campaign_id": f"toy-publish-{digest[:12]}",
        "definition_sha256": digest, "definition": spec}))
    return root / "campaign.yaml"


def _one_design(design_dir: Path, name: str) -> None:
    design_dir.mkdir(parents=True, exist_ok=True)
    (design_dir / f"{name}.pdb").write_text(_pdb(
        _chain("B", TARGET_SEQ, (0, 0, 0), serial=1)
        + _chain("C", TARGET_SEQ, (0, 10, 0), serial=200)
        + _chain("D", TARGET_SEQ[:14], (0, 20, 0), serial=400)
        + _chain("A", "YWVTSRQPNMLK", (0, 3, 3), serial=600)))


def test_score_designs_publishes_by_default(tmp_path):
    spec = _local_spec(tmp_path)
    _one_design(tmp_path / "designs", "0_model_0")
    report = D.score_designs(spec, tmp_path / "designs",
                             cache=tmp_path / "structures")
    assert report["designs_scored"] == 1
    published = spec.parent / "published"
    assert (published / "designs.json").is_file()
    assert (published / "designs.csv").is_file()


def test_a_control_can_score_without_touching_the_published_results(tmp_path):
    spec = _local_spec(tmp_path)
    _one_design(tmp_path / "designs", "0_model_0")
    published = spec.parent / "published"
    (published / "designs.json").write_text('{"the real run": true}')
    (published / "designs.csv").write_text("the real run\n")

    report = D.score_designs(spec, tmp_path / "designs",
                             cache=tmp_path / "structures", publish=False)

    assert report["designs_scored"] == 1          # it still scores
    assert json.loads((published / "designs.json").read_text()) == {
        "the real run": True}
    assert (published / "designs.csv").read_text() == "the real run\n"


def test_the_known_answer_control_does_not_publish():
    """Read off the script itself: the control calls score_designs with a
    default campaign argument of the PILOT, whose published results are
    committed to this repository."""
    source = (Path(__file__).resolve().parents[1] / "scripts"
              / "known_answer_check.py").read_text()
    assert "publish=False" in source


# ------------------------- campaign 5: comparison values pinned by content
# Campaign 4 wrote the pilot's ten off-footprint values into campaign.yaml.
# Campaign 5 compares against a hundred, and pins the published file by sha256
# instead: for a hundred numbers that is the stronger provenance, not the
# weaker, because a hundred numbers transcribed by hand can be mistyped.

def _published(tmp_path: Path, values: list[float], *,
               campaign_id: str = "prior-000000000000",
               field: str = "off_footprint_A2") -> tuple[Path, str]:
    path = tmp_path / "prior.json"
    path.write_text(json.dumps({
        "campaign_id": campaign_id,
        "designs": [{field: v} for v in values]}, indent=2))
    digest = __import__("hashlib").sha256(path.read_bytes()).hexdigest()
    return path, digest


def test_a_written_out_comparison_still_works(tmp_path):
    """Campaign 4's form must keep working: its report has to keep reproducing."""
    values, provenance = D._comparison_values(
        {"pilot_off_footprint_A2": [1.0, 2.0, 3.0]}, "off_footprint_A2")
    assert values == [1.0, 2.0, 3.0]
    assert provenance["form"] == "written into campaign.yaml"
    assert provenance["n"] == 3


def test_a_pinned_comparison_is_read_and_verified(tmp_path):
    path, digest = _published(tmp_path, [10.0, 20.0, 30.0])
    values, provenance = D._comparison_values({"comparison_from_published": {
        "file": str(path), "sha256": digest,
        "campaign_id": "prior-000000000000"}}, "off_footprint_A2")
    assert values == [10.0, 20.0, 30.0]
    assert provenance["sha256"] == digest
    assert provenance["n"] == 3


def test_a_pinned_comparison_refuses_a_changed_file(tmp_path):
    """The comparison a hypothesis was registered against cannot move."""
    path, digest = _published(tmp_path, [10.0, 20.0, 30.0])
    path.write_text(path.read_text().replace("30.0", "31.0"))
    with pytest.raises(D.DesignError, match="does not match the sha256"):
        D._comparison_values({"comparison_from_published": {
            "file": str(path), "sha256": digest}}, "off_footprint_A2")


def test_a_pinned_comparison_refuses_the_wrong_campaign(tmp_path):
    path, digest = _published(tmp_path, [1.0], campaign_id="other-999999999999")
    with pytest.raises(D.DesignError, match="pinned to"):
        D._comparison_values({"comparison_from_published": {
            "file": str(path), "sha256": digest,
            "campaign_id": "prior-000000000000"}}, "off_footprint_A2")


def test_a_pinned_comparison_refuses_a_missing_column(tmp_path):
    path, digest = _published(tmp_path, [1.0])
    with pytest.raises(D.DesignError, match="no column"):
        D._comparison_values({"comparison_from_published": {
            "file": str(path), "sha256": digest}}, "nonexistent_column")


def test_a_hypothesis_without_comparison_values_is_refused():
    with pytest.raises(D.DesignError, match="needs its comparison values"):
        D._comparison_values({"prediction": "something"}, "off_footprint_A2")


# --------------------------------------------- campaign 5: H2, the other half
# H1 predicts shorter binders spill less; H2 predicts they also cover less.
# Registering only the benefit would be the dishonest half of the experiment.

def _h2_spec(tmp_path: Path, clearing: int, n: int, *,
             declared: int | None = None) -> Path:
    spec_path = _local_spec(tmp_path)
    spec = yaml.safe_load(spec_path.read_text())
    floor = spec["pass_criteria"]["min_coverage_A2"]
    values = [floor + 1.0] * clearing + [floor - 100.0] * (n - clearing)
    path, digest = _published(tmp_path, values, field="coverage_A2")
    spec["hypotheses"] = {"H2_shorter_binders_cover_less": {
        "prediction": "fewer clear the coverage floor",
        "comparison_group": "the prior campaign",
        "comparison_clearing": clearing if declared is None else declared,
        "comparison_from_published": {
            "file": str(path), "sha256": digest,
            "campaign_id": "prior-000000000000",
            "field": "coverage_A2", "threshold": floor}}}
    spec_path.write_text(yaml.safe_dump(spec, sort_keys=True))
    from dq8screen import footprint as F
    digest2 = __import__("hashlib").sha256(F._canonical(spec).encode()).hexdigest()
    (spec_path.parent / "published" / "campaign.registered.json").write_text(
        json.dumps({"campaign_id": f"toy-publish-{digest2[:12]}",
                    "definition_sha256": digest2, "definition": spec}))
    return spec_path


def test_h2_is_tested_against_the_pinned_proportion(tmp_path):
    spec = _h2_spec(tmp_path, clearing=56, n=100)
    _one_design(tmp_path / "designs", "0_model_0")
    report = D.score_designs(spec, tmp_path / "designs",
                             cache=tmp_path / "structures", publish=False)
    h2 = report["H2_shorter_binders_cover_less"]
    assert h2["clearing_there"] == 56 and h2["n_there"] == 100
    assert h2["n_here"] == 1
    assert h2["comparison_provenance"]["form"] == "pinned published file"
    assert 0.0 <= h2["p"] <= 1.0
    assert isinstance(h2["supported"], bool)


def test_h2_refuses_a_declared_count_the_pinned_file_contradicts(tmp_path):
    """The declared number and the pinned file must agree, or nothing is tested."""
    spec = _h2_spec(tmp_path, clearing=56, n=100, declared=70)
    _one_design(tmp_path / "designs", "0_model_0")
    with pytest.raises(D.DesignError, match="declares 70"):
        D.score_designs(spec, tmp_path / "designs",
                        cache=tmp_path / "structures", publish=False)


# --------------------------------------------------------------- the arms
#
# dq8-binder-exposed is a two-arm A/B whose only variable is a list of eight
# residue labels handed to rfd3 as `select_exposed`. Everything that could make
# that untrue is tested here against the REAL campaign file rather than a toy
# one, because the control the campaign registers is a claim about the actual
# written inputs.

EXPOSED_ROOT = Path(__file__).resolve().parents[1] / "campaigns" / "dq8-binder-exposed"


def _exposed_copy(tmp_path: Path) -> Path:
    """The real campaign, prepared somewhere this test may write."""
    root = tmp_path / "dq8-binder-exposed"
    root.mkdir()
    (root / "campaign.yaml").write_text(
        (EXPOSED_ROOT / "campaign.yaml").read_text())
    return root / "campaign.yaml"


@pytest.mark.skipif(not EXPOSED_ROOT.exists(), reason="campaign 6 not present")
def test_the_two_arm_inputs_differ_only_in_select_exposed(tmp_path):
    """The registered `arm_input_difference` control.

    A two-arm experiment whose arms differ in some second way nobody noticed is
    worse than no experiment at all. This reads the two files rfd3 is actually
    given and asserts the difference is exactly one key.
    """
    spec_path = _exposed_copy(tmp_path)
    D.prepare(spec_path, cache=EXPOSED_ROOT / "_work" / "structures")
    work = spec_path.parent / "_work"
    baseline = json.loads((work / "designs.baseline.json").read_text())
    exposed = json.loads((work / "designs.exposed.json").read_text())

    (b_name, b_entry), = baseline.items()
    (e_name, e_entry), = exposed.items()
    assert b_name == "dq8-binder-exposed-baseline"
    assert e_name == "dq8-binder-exposed-exposed"
    assert "select_exposed" not in b_entry
    assert e_entry["select_exposed"] == "C4,C14,C9,B72,B63,B61,A67,C3"
    assert {k: v for k, v in e_entry.items() if k != "select_exposed"} == b_entry


@pytest.mark.skipif(not EXPOSED_ROOT.exists(), reason="campaign 6 not present")
def test_the_exposed_residues_are_not_also_hotspots(tmp_path):
    """Telling rfd3 to contact a residue and to leave it exposed is a
    contradiction it would resolve silently."""
    spec_path = _exposed_copy(tmp_path)
    manifest = D.prepare(spec_path, cache=EXPOSED_ROOT / "_work" / "structures")
    exposed = set(json.loads(
        (spec_path.parent / "_work" / "designs.exposed.json").read_text()
    )["dq8-binder-exposed-exposed"]["select_exposed"].split(","))
    assert exposed and not exposed & set(manifest["hotspots"])


def test_an_exposed_residue_that_is_a_hotspot_is_refused(tmp_path):
    """The registered `exposed_hotspot_disjointness` control.

    Built from a source that genuinely does name the residue, so the check
    being tested is the disjointness one and not the re-derivation that runs
    before it: a test that trips an earlier guard proves nothing about a later
    one.
    """
    source = tmp_path / "spill.json"
    source.write_text(json.dumps({"designs_analysed": 1, "spill_ranked": [
        {"residue": "A/5/GLU", "share_of_all_spill": 0.9}]}))
    import hashlib
    spec = {
        "name": "toy",
        "design": {
            "spill_source": str(source),
            "spill_source_sha256": hashlib.sha256(source.read_bytes()).hexdigest(),
            "spill_selection_rule": "at least 5% of all off-footprint area",
            "spill_residues": ["A/5/GLU"],
            "spill_residues_renumbered": "A5",
            "backbones": 2,
            "arms": [{"id": "baseline", "select_exposed": None, "backbones": 1,
                      "n_batches": 1, "seed": 1},
                     {"id": "exposed", "select_exposed": "registered_spill_residues",
                      "backbones": 1, "n_batches": 1, "seed": 2}],
        },
    }
    renumber = {"A": {"5": 5}}
    with pytest.raises(D.DesignError, match="both a hotspot and marked exposed"):
        D.resolve_arms(spec, renumber, ["A5", "A7"])
    # and with the hotspot elsewhere it resolves
    arms = D.resolve_arms(spec, renumber, ["A7"])
    assert [a["select_exposed"] for a in arms] == [None, ["A5"]]


@pytest.mark.skipif(not EXPOSED_ROOT.exists(), reason="campaign 6 not present")
def test_the_spill_residues_must_re_derive_from_their_source(tmp_path):
    """The registered `spill_source_integrity` control, first half.

    The list is checked against the measurement it was read off, not merely
    carried beside it. Dropping one residue from the registered list must fail
    even though the file it came from is untouched.
    """
    spec_path = _exposed_copy(tmp_path)
    spec = yaml.safe_load(spec_path.read_text())
    spec["design"]["spill_residues"] = spec["design"]["spill_residues"][:-1]
    spec_path.write_text(yaml.safe_dump(spec))
    with pytest.raises(D.DesignError, match="do not reproduce"):
        D.prepare(spec_path, cache=EXPOSED_ROOT / "_work" / "structures")


@pytest.mark.skipif(not EXPOSED_ROOT.exists(), reason="campaign 6 not present")
def test_a_changed_spill_source_is_refused(tmp_path, monkeypatch):
    """The second half: the source must hash to what is registered."""
    spec_path = _exposed_copy(tmp_path)
    spec = yaml.safe_load(spec_path.read_text())
    spec["design"]["spill_source_sha256"] = "0" * 64
    spec_path.write_text(yaml.safe_dump(spec))
    with pytest.raises(D.DesignError, match="pinned to"):
        D.prepare(spec_path, cache=EXPOSED_ROOT / "_work" / "structures")


@pytest.mark.skipif(not EXPOSED_ROOT.exists(), reason="campaign 6 not present")
def test_arms_that_do_not_sum_to_the_registered_backbones_are_refused(tmp_path):
    """75 and 75 must be the 150 the budget was projected from. An arm count
    that silently disagreed would either halve the experiment or double the
    bill, and the bill is paid on a rented card."""
    spec_path = _exposed_copy(tmp_path)
    spec = yaml.safe_load(spec_path.read_text())
    spec["design"]["arms"][1]["backbones"] = 50
    spec_path.write_text(yaml.safe_dump(spec))
    with pytest.raises(D.DesignError, match="sum to 125 backbones"):
        D.prepare(spec_path, cache=EXPOSED_ROOT / "_work" / "structures")


@pytest.mark.skipif(not EXPOSED_ROOT.exists(), reason="campaign 6 not present")
def test_the_renumbered_spill_residues_are_checked_against_the_target(tmp_path):
    """1JK8's numbering does not survive the trip into rfd3's input: chain B
    shifts by two, and chain A does not shift at all because 1JK8 numbers both
    A9 and A9A and the insertion code cancels the offset. Registering the
    renumbered line and checking it is how that stays true."""
    spec_path = _exposed_copy(tmp_path)
    spec = yaml.safe_load(spec_path.read_text())
    spec["design"]["spill_residues_renumbered"] = "C4,C14,C9,B74,B65,B63,A67,C3"
    spec_path.write_text(yaml.safe_dump(spec))
    with pytest.raises(D.DesignError, match="do not match the target's numbering"):
        D.prepare(spec_path, cache=EXPOSED_ROOT / "_work" / "structures")


# ------------------------------------------- scoring a two-arm campaign

def _arm_spec(tmp_path: Path, *, pin: Path | None = None,
              hypotheses: bool = True) -> Path:
    """A registered two-arm campaign over the local toy reference."""
    import hashlib
    structures = tmp_path / "structures"
    structures.mkdir(exist_ok=True)
    (structures / "TST.pdb").write_text(_pdb(
        _chain("A", TARGET_SEQ, (0, 0, 0), serial=1)
        + _chain("B", TARGET_SEQ, (0, 10, 0), serial=200)
        + _chain("C", TARGET_SEQ[:14], (0, 20, 0), serial=400)))
    fp = tmp_path / "fp.json"
    fp.write_text(json.dumps({"frame": "TST", "campaign_id": "fp-123456789abc",
                              "residues": ["A/1/ALA", "A/2/CYS", "A/3/ASP"]}))
    source = tmp_path / "spill.json"
    source.write_text(json.dumps({"designs_analysed": 2, "spill_ranked": [
        {"residue": "A/10/LEU", "share_of_all_spill": 0.6},
        {"residue": "A/11/MET", "share_of_all_spill": 0.3},
        {"residue": "A/12/ASN", "share_of_all_spill": 0.01}]}))
    spec = {
        "name": "toy-arms",
        "inherits": {"footprint_file": str(fp),
                     "footprint_campaign_id": "fp-123456789abc"},
        "reference": {"pdb_id": "TST", "alpha_chain": "A", "beta_chain": "B",
                      "peptide_chain": "C",
                      "groove_domains": {"alpha1": [1, 60], "beta1": [1, 60]}},
        "design": {
            "binder_length_range": [10, 20],
            "backbones": 4,
            "spill_source": str(source),
            "spill_source_sha256": hashlib.sha256(source.read_bytes()).hexdigest(),
            "spill_selection_rule": "at least 5% of all off-footprint area",
            "spill_residues": ["A/10/LEU", "A/11/MET"],
            "spill_residues_renumbered": "A10,A11",
            "arms": [
                {"id": "baseline", "select_exposed": None, "backbones": 2,
                 "n_batches": 1, "seed": 1},
                {"id": "exposed", "select_exposed": "registered_spill_residues",
                 "backbones": 2, "n_batches": 1, "seed": 2}],
        },
        "method": {"probe_radius_A": 1.4, "sasa_points_per_atom": 32,
                   "clash_distance_A": 2.2, "max_frame_rmsd_A": 1.0},
        "pass_criteria": {"min_coverage_A2": 867.7, "min_specificity": 0.973,
                          "max_hard_clashes": 0,
                          "max_abs_confounder_correlation": 0.5},
    }
    if hypotheses:
        spec["hypotheses"] = {
            "H1_exposed_conditioning_reduces_targeted_spill": {
                "prediction": "less on the named residues",
                "field": "spill_on_registered_residues_A2",
                "arms": ["exposed", "baseline"]},
            "H2_exposed_conditioning_raises_specificity": {
                "prediction": "higher specificity",
                "field": "specificity", "arms": ["exposed", "baseline"]},
            "H3_exposed_conditioning_costs_coverage": {
                "prediction": "lower coverage rate"},
            "H4_the_spill_is_moved_not_removed": {
                "prediction": "more elsewhere",
                "field": "spill_off_registered_residues_A2",
                "arms": ["exposed", "baseline"]},
        }
    if pin is not None:
        spec["ab_interpretability_pin"] = {
            "campaign_id": "prior-000000000000",
            "file": str(pin), "field": "off_footprint_A2",
            "sha256": hashlib.sha256(pin.read_bytes()).hexdigest()}
    root = tmp_path / "camp"
    root.mkdir(exist_ok=True)
    (root / "campaign.yaml").write_text(yaml.safe_dump(spec, sort_keys=True))
    from dq8screen import footprint as F
    digest = hashlib.sha256(F._canonical(spec).encode()).hexdigest()
    published = root / "published"
    published.mkdir(exist_ok=True)
    (published / "campaign.registered.json").write_text(json.dumps({
        "campaign_id": f"toy-arms-{digest[:12]}",
        "definition_sha256": digest, "definition": spec}))
    return root / "campaign.yaml"


def _arm_design(design_dir: Path, arm: str, n: int, *, shift=(0, 3, 3)) -> None:
    design_dir.mkdir(parents=True, exist_ok=True)
    (design_dir / f"designs_toy-arms-{arm}_{n}_model_0.pdb").write_text(_pdb(
        _chain("B", TARGET_SEQ, (0, 0, 0), serial=1)
        + _chain("C", TARGET_SEQ, (0, 10, 0), serial=200)
        + _chain("D", TARGET_SEQ[:14], (0, 20, 0), serial=400)
        + _chain("A", "YWVTSRQPNMLK", shift, serial=600)))


def test_each_design_is_attributed_to_its_arm(tmp_path):
    spec = _arm_spec(tmp_path)
    for i in range(3):
        _arm_design(tmp_path / "designs", "baseline", i)
        _arm_design(tmp_path / "designs", "exposed", i, shift=(0, 3, 4))
    report = D.score_designs(spec, tmp_path / "designs",
                             cache=tmp_path / "structures", publish=False)
    assert report["designs_scored"] == 6
    assert sorted({r["arm"] for r in report["designs"]}) == ["baseline", "exposed"]
    assert report["arms"]["baseline"]["designs"] == 3
    assert report["arms"]["exposed"]["designs"] == 3


def test_a_design_belonging_to_no_arm_is_rejected_not_pooled(tmp_path):
    """A stray file from another campaign would otherwise be silently counted
    into whichever arm it landed next to."""
    spec = _arm_spec(tmp_path)
    for i in range(3):
        _arm_design(tmp_path / "designs", "baseline", i)
        _arm_design(tmp_path / "designs", "exposed", i, shift=(0, 3, 4))
    _one_design(tmp_path / "designs", "designs_somethingelse_0_model_0")
    report = D.score_designs(spec, tmp_path / "designs",
                             cache=tmp_path / "structures", publish=False)
    assert report["designs_scored"] == 6
    assert any("belongs to no registered arm" in e["error"]
               for e in report["rejections"])


def test_the_spill_columns_split_the_off_footprint_area(tmp_path):
    """The two spill columns must account for all of it and nothing more."""
    spec = _arm_spec(tmp_path)
    for i in range(3):
        _arm_design(tmp_path / "designs", "baseline", i)
        _arm_design(tmp_path / "designs", "exposed", i, shift=(0, 3, 4))
    report = D.score_designs(spec, tmp_path / "designs",
                             cache=tmp_path / "structures", publish=False)
    for row in report["designs"]:
        on = row["spill_on_registered_residues_A2"]
        off = row["spill_off_registered_residues_A2"]
        assert on >= 0 and off >= 0
        assert abs((on + off) - row["off_footprint_A2"]) <= 0.2, row


def test_the_four_arm_hypotheses_are_all_computed(tmp_path):
    spec = _arm_spec(tmp_path)
    for i in range(4):
        _arm_design(tmp_path / "designs", "baseline", i)
        _arm_design(tmp_path / "designs", "exposed", i, shift=(0, 3, 4 + i * 0.1))
    report = D.score_designs(spec, tmp_path / "designs",
                             cache=tmp_path / "structures", publish=False)
    for name, key in (
            ("H1_exposed_conditioning_reduces_targeted_spill", "U"),
            ("H2_exposed_conditioning_raises_specificity", "U"),
            ("H3_exposed_conditioning_costs_coverage", "table"),
            ("H4_the_spill_is_moved_not_removed", "U")):
        assert name in report, name
        assert key in report[name], (name, key)
        assert "p" in report[name] and "supported" in report[name]


def test_a_hypothesis_whose_registered_field_the_code_does_not_test_is_refused(tmp_path):
    """The campaign file and the code have to agree about what is being tested,
    and the campaign file is the one inside the hash."""
    spec_path = _arm_spec(tmp_path)
    spec = yaml.safe_load(spec_path.read_text())
    spec["hypotheses"]["H1_exposed_conditioning_reduces_targeted_spill"]["field"] = \
        "specificity"
    spec_path.write_text(yaml.safe_dump(spec, sort_keys=True))
    published = spec_path.parent / "published" / "campaign.registered.json"
    import hashlib
    from dq8screen import footprint as F
    digest = hashlib.sha256(F._canonical(spec).encode()).hexdigest()
    published.write_text(json.dumps({"campaign_id": f"toy-arms-{digest[:12]}",
                                     "definition_sha256": digest,
                                     "definition": spec}))
    for i in range(4):
        _arm_design(tmp_path / "designs", "baseline", i)
        _arm_design(tmp_path / "designs", "exposed", i, shift=(0, 3, 4))
    with pytest.raises(D.DesignError, match="must agree before the campaign runs"):
        D.score_designs(spec_path, tmp_path / "designs",
                        cache=tmp_path / "structures", publish=False)


def _prior_published(tmp_path: Path, values: list[float]) -> Path:
    """An earlier campaign's published designs, to pin the A/B control to."""
    path = tmp_path / "prior-designs.json"
    path.write_text(json.dumps({
        "campaign_id": "prior-000000000000",
        "designs": [{"off_footprint_A2": v} for v in values]}, indent=2))
    return path


def test_the_ab_control_reports_run_to_run_beside_the_treatment(tmp_path):
    """The registered `ab_interpretability` control.

    Campaigns 4 and 5 both compared across runs with nothing like this, and
    campaign 5's two flat results are exactly the case where knowing the
    run-to-run size would have changed how they were read.
    """
    pin = _prior_published(tmp_path, [40.0, 41.0, 42.0, 43.0, 44.0])
    spec = _arm_spec(tmp_path, pin=pin)
    for i in range(4):
        _arm_design(tmp_path / "designs", "baseline", i)
        _arm_design(tmp_path / "designs", "exposed", i, shift=(0, 3, 4 + i * 0.1))
    report = D.score_designs(spec, tmp_path / "designs",
                             cache=tmp_path / "structures", publish=False)
    ab = report["ab_interpretability"]
    assert ab["treatment_arm"] == "exposed" and ab["control_arm"] == "baseline"
    assert ab["run_to_run_effect"] is not None
    assert ab["treatment_effect"] is not None
    assert ab["comparison_provenance"]["form"] == "pinned published file"
    assert isinstance(ab["interpretable"], bool)
    # Whatever the verdict, it is attached to every hypothesis.
    for name in ("H1_exposed_conditioning_reduces_targeted_spill",
                 "H2_exposed_conditioning_raises_specificity",
                 "H3_exposed_conditioning_costs_coverage",
                 "H4_the_spill_is_moved_not_removed"):
        assert report[name]["ab_interpretable"] == ab["interpretable"]


def test_an_uninterpretable_ab_withholds_support_from_every_hypothesis(tmp_path):
    """A p-value under 0.05 is reported, and `supported` still comes back False
    when run-to-run variation is as large as the treatment. The nominal result
    is kept beside it rather than hidden."""
    # A pinned prior nowhere near the baseline arm: run-to-run swamps everything.
    pin = _prior_published(tmp_path, [900.0, 901.0, 902.0, 903.0, 904.0])
    spec = _arm_spec(tmp_path, pin=pin)
    for i in range(4):
        _arm_design(tmp_path / "designs", "baseline", i)
        _arm_design(tmp_path / "designs", "exposed", i, shift=(0, 3, 4 + i * 0.1))
    report = D.score_designs(spec, tmp_path / "designs",
                             cache=tmp_path / "structures", publish=False)
    ab = report["ab_interpretability"]
    assert ab["interpretable"] is False
    assert "UNINTERPRETABLE" in ab["verdict"]
    for name in ("H1_exposed_conditioning_reduces_targeted_spill",
                 "H2_exposed_conditioning_raises_specificity",
                 "H4_the_spill_is_moved_not_removed"):
        h = report[name]
        assert h["supported"] is False
        assert "supported_nominally" in h


def test_the_ab_control_refuses_a_pin_that_has_changed(tmp_path):
    pin = _prior_published(tmp_path, [40.0, 41.0, 42.0])
    spec_path = _arm_spec(tmp_path, pin=pin)
    pin.write_text(pin.read_text().replace("40.0", "99.0"))
    for i in range(4):
        _arm_design(tmp_path / "designs", "baseline", i)
        _arm_design(tmp_path / "designs", "exposed", i, shift=(0, 3, 4))
    with pytest.raises(D.DesignError, match="does not match the sha256"):
        D.score_designs(spec_path, tmp_path / "designs",
                        cache=tmp_path / "structures", publish=False)


# ---------------------------------------------------------------------------
# Which arm a design belongs to.
#
# 17 Dec 2026, 01:19 UTC: the pod script's per-arm count said `arm baseline has
# 0 of 75 backbones` and refused to go on, with all 150 backbones sitting on
# disk, 75 to each arm. rfd3 names an output
# `<input file stem>_<key>_<batch>_model_<k>` and campaign 6 gives it one input
# file per arm, so the stem carries the arm name too. Both the script and this
# scorer were matching `designs_<key>_` as a prefix and matching nothing.
#
# These are the real names, copied off that run's own directory listing, not
# assembled from what the inputs were called.

REAL_DESIGN_NAMES = {
    "designs.baseline_dq8-binder-exposed-baseline_0_model_0.cif.gz":
        "baseline",
    "designs.baseline_dq8-binder-exposed-baseline_12_model_3.cif.gz":
        "baseline",
    "designs.exposed_dq8-binder-exposed-exposed_0_model_0.cif.gz":
        "exposed",
    "designs.exposed_dq8-binder-exposed-exposed_14_model_4.cif.gz":
        "exposed",
}


def _exposed_spec():
    return yaml.safe_load((EXPOSED_ROOT / "campaign.yaml").read_text())


def test_every_real_design_name_lands_in_its_own_arm():
    markers = D.arm_markers(_exposed_spec())
    assert len(markers) == 2
    for name, want in REAL_DESIGN_NAMES.items():
        assert D.arm_of(name, markers) == want, name


def test_the_prefix_match_this_replaced_really_did_fail():
    """Without this the test above could pass for the wrong reason. The form
    that cost a billing pod its design step has to be shown to match nothing."""
    spec = _exposed_spec()
    old = [f"designs_{spec['name']}-{a['id']}_"
           for a in spec["design"]["arms"]]
    for name in REAL_DESIGN_NAMES:
        assert not any(name.startswith(p) for p in old), (
            f"{name} does start with one of {old}, so the bug this guards "
            f"against is not the bug that happened")


def test_a_design_from_another_campaign_belongs_to_no_arm():
    markers = D.arm_markers(_exposed_spec())
    # campaign 5's real naming, from its own published output
    assert D.arm_of(
        "designs_dq8-binder-complex_29_model_4.cif.gz", markers) is None


def test_an_arm_name_is_matched_whole_not_as_a_fragment():
    """`-exposed` and `-baseline` must not be able to match each other, and a
    key must not match a longer key it is a fragment of."""
    markers = D.arm_markers(_exposed_spec())
    assert D.arm_of(
        "designs.exposed_dq8-binder-exposed-exposed_3_model_1.cif.gz",
        markers) == "exposed"
    # a hypothetical longer arm id must not be read as the shorter one
    assert D.arm_of(
        "designs.x_dq8-binder-exposed-baseline2_3_model_1.cif.gz",
        markers) is None
