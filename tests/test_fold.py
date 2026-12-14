"""The forward fold, and the ways it could return a confident wrong number.

The self-consistency RMSD is the one number in this campaign that decides
whether a design is a protein or a shape, and almost every way of getting it
wrong produces a plausible-looking value rather than an error. If the
prediction were compared position-by-position instead of by alignment, one
missing residue would shift every pair after it and condemn a correct
structure. If the two were not superposed, the number would measure where RF3
happened to centre its output. If pLDDT were read on the wrong scale, every
design would be rejected and the campaign would read as "nothing folded".

So the tests here are mostly refusals and invariances, and the statistics are
pinned against values computed with scipy rather than against themselves.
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

from dq8screen import fold as FO  # noqa: E402
from dq8screen import structure as S  # noqa: E402
from test_design import AA1_3, TARGET_SEQ, _chain, _pdb  # noqa: E402

# The binder must not look like the target. TARGET_SEQ runs up the
# alphabet, so this runs down it: a global alignment of the two finds
# almost no collinear matches, and the chain mapping assigns the target
# chains to the target rather than claiming the binder as one of them.
BINDER_SEQ = "YWVTSRQPNMLKIHGFEDCA"


def _rotation(angle: float) -> np.ndarray:
    c, s = np.cos(angle), np.sin(angle)
    return np.array([[c, -s, 0.0], [s, c, 0.0], [0.0, 0.0, 1.0]])


def _helixish(seq: str, chain: str = "A", jitter: float = 0.0,
              seed: int = 0) -> list[S.Residue]:
    """A chain with some shape to it, so an RMSD is not trivially zero."""
    rng = np.random.default_rng(seed)
    lines = []
    for i, aa in enumerate(seq):
        t = i * 0.6
        x, y, z = 5.0 * np.cos(t), 5.0 * np.sin(t), i * 1.5
        if jitter:
            x, y, z = np.array([x, y, z]) + rng.normal(0, jitter, 3)
        lines.append(
            f"ATOM  {i + 1:5d}  CA  {AA1_3[aa]} {chain}{i + 1:4d}    "
            f"{x:8.3f}{y:8.3f}{z:8.3f}  1.00  0.00           C")
    return S.parse_pdb(_pdb(lines))


# ------------------------------------------------------ self-consistency

def test_identical_structures_give_zero_rmsd():
    design = _helixish(TARGET_SEQ[:40])
    out = FO.self_consistency(design, design)
    assert out["rmsd_A"] == pytest.approx(0.0, abs=1e-6)
    assert out["aligned_residues"] == 40


def test_rmsd_is_invariant_to_rotation_and_translation():
    """A prediction is not placed in anyone's frame. If the RMSD moved when
    the prediction did, it would be measuring where RF3 centred its output."""
    design = _helixish(TARGET_SEQ[:40])
    moved = S.apply_transform(design, _rotation(0.9), np.array([17.0, -3.0, 8.0]))
    out = FO.self_consistency(moved, design)
    assert out["rmsd_A"] == pytest.approx(0.0, abs=1e-6)


def test_a_different_shape_gives_a_real_rmsd():
    design = _helixish(TARGET_SEQ[:40], seed=1)
    predicted = _helixish(TARGET_SEQ[:40], jitter=1.5, seed=2)
    out = FO.self_consistency(predicted, design)
    assert 0.5 < out["rmsd_A"] < 6.0


def test_a_missing_residue_does_not_destroy_the_rmsd():
    """The alignment is the point. Dropping residue 10 from the prediction
    shifts every later position; comparing by index would report a large RMSD
    for a structure that is otherwise identical."""
    design = _helixish(TARGET_SEQ[:40])
    predicted = [r for i, r in enumerate(design) if i != 10]
    out = FO.self_consistency(predicted, design)
    assert out["rmsd_A"] == pytest.approx(0.0, abs=1e-6)
    assert out["aligned_residues"] == 39


def test_refuses_an_unrelated_sequence():
    design = _helixish(TARGET_SEQ[:40])
    other = _helixish("W" * 40)
    with pytest.raises(FO.FoldError, match="not the same sequence"):
        FO.self_consistency(other, design)


def test_refuses_too_short_an_overlap():
    design = _helixish(TARGET_SEQ[:40])
    with pytest.raises(FO.FoldError, match="aligned residues"):
        FO.self_consistency(design[:5], design)


# ------------------------------------------------------------ the inputs

def _mpnn_design(tmp_path: Path, name: str, binder_seq: str) -> Path:
    """What ProteinMPNN writes: the design with a real sequence on it."""
    lines = (_chain("C", TARGET_SEQ, (0, 0, 0), serial=1)
             + _chain("D", TARGET_SEQ, (0, 10, 0), serial=200)
             + _chain("A", binder_seq, (0, 5, 6), serial=400))
    path = tmp_path / f"{name}.pdb"
    path.write_text(_pdb(lines))
    return path


def _spec(tmp_path: Path, **overrides) -> Path:
    """A campaign just real enough for fold_inputs, pointing at a local PDB."""
    reference = tmp_path / "structures" / "TST.pdb"
    reference.parent.mkdir(parents=True, exist_ok=True)
    reference.write_text(_pdb(
        _chain("A", TARGET_SEQ, (0, 0, 0), serial=1)
        + _chain("B", TARGET_SEQ, (0, 10, 0), serial=200)
        + _chain("C", TARGET_SEQ[:14], (0, 20, 0), serial=400)))
    spec = {
        "name": "test-fold",
        "reference": {"pdb_id": "TST", "alpha_chain": "A", "beta_chain": "B",
                      "peptide_chain": "C",
                      "groove_domains": {"alpha1": [1, 60], "beta1": [1, 60]}},
        "design": {"binder_length_range": [10, 20]},
        "fold": {"seed": 4242},
        "method": {"max_frame_rmsd_A": 1.0, "probe_radius_A": 1.4,
                   "sasa_points_per_atom": 32, "clash_distance_A": 2.2},
        "pass_criteria": {"max_self_consistency_rmsd_A": 2.0,
                          "min_overall_plddt": 0.80,
                          "max_abs_confounder_correlation": 0.5},
    }
    spec.update(overrides)
    root = tmp_path / "campaign"
    root.mkdir(exist_ok=True)
    (root / "campaign.yaml").write_text(yaml.safe_dump(spec, sort_keys=True))

    from dq8screen import footprint as F
    digest = __import__("hashlib").sha256(F._canonical(spec).encode()).hexdigest()
    published = root / "published"
    published.mkdir(exist_ok=True)
    (published / "campaign.registered.json").write_text(json.dumps({
        "campaign_id": f"test-fold-{digest[:12]}",
        "definition_sha256": digest, "definition": spec}))
    return root / "campaign.yaml"


def test_fold_inputs_writes_the_components_schema(tmp_path):
    """RF3 reads data["components"]. The AlphaFold3-style "sequences" key that
    ships as an example in the same package raises KeyError here, so the shape
    of this file is worth pinning."""
    seqs = tmp_path / "seqs"
    seqs.mkdir()
    _mpnn_design(seqs, "0_model_0_b0_d0", BINDER_SEQ)
    spec = _spec(tmp_path)
    out = tmp_path / "fold_inputs.json"
    result = FO.fold_inputs(spec, seqs, out, mode="monomer",
                            cache=tmp_path / "structures")
    assert result["written"] == 1
    doc = json.loads(out.read_text())
    assert isinstance(doc, list)
    assert set(doc[0]) == {"name", "components"}
    assert "sequences" not in doc[0]
    component = doc[0]["components"][0]
    assert component["seq"] == BINDER_SEQ
    assert component["chain_id"] == "A"
    assert component["chain_type"] == "polypeptide(L)"
    assert doc[0]["name"].endswith("__monomer")


def test_monomer_carries_the_binder_alone_and_complex_carries_the_target(tmp_path):
    seqs = tmp_path / "seqs"
    seqs.mkdir()
    _mpnn_design(seqs, "0_model_0_b0_d0", BINDER_SEQ)
    spec = _spec(tmp_path)

    mono = tmp_path / "m.json"
    FO.fold_inputs(spec, seqs, mono, mode="monomer", cache=tmp_path / "structures")
    assert len(json.loads(mono.read_text())[0]["components"]) == 1

    comp = tmp_path / "c.json"
    FO.fold_inputs(spec, seqs, comp, mode="complex", cache=tmp_path / "structures")
    components = json.loads(comp.read_text())[0]["components"]
    assert len(components) == 4
    assert [c["chain_id"] for c in components] == ["A", "B", "C", "D"]
    assert components[0]["seq"] == BINDER_SEQ


def test_fold_inputs_refuses_a_bare_backbone(tmp_path):
    """Pointed at the design directory instead of ProteinMPNN's output, every
    binder is poly-glycine. Folding that would produce a table of numbers
    about nothing."""
    seqs = tmp_path / "seqs"
    seqs.mkdir()
    _mpnn_design(seqs, "0_model_0", "G" * 20)
    spec = _spec(tmp_path)
    with pytest.raises(FO.FoldError, match="poly-glycine"):
        FO.fold_inputs(spec, seqs, tmp_path / "out.json",
                       cache=tmp_path / "structures")


def test_fold_inputs_needs_structures(tmp_path):
    seqs = tmp_path / "seqs"
    seqs.mkdir()
    spec = _spec(tmp_path)
    with pytest.raises(FO.FoldError, match="write_structures"):
        FO.fold_inputs(spec, seqs, tmp_path / "out.json",
                       cache=tmp_path / "structures")


def test_fold_inputs_refuses_an_unknown_mode(tmp_path):
    spec = _spec(tmp_path)
    with pytest.raises(FO.FoldError, match="monomer or complex"):
        FO.fold_inputs(spec, tmp_path, tmp_path / "out.json", mode="dimer")


def test_limit_truncates_but_keeps_the_seeded_order(tmp_path):
    seqs = tmp_path / "seqs"
    seqs.mkdir()
    for i in range(8):
        _mpnn_design(seqs, f"0_model_{i}_b0_d0", BINDER_SEQ)
    spec = _spec(tmp_path)

    full = tmp_path / "full.json"
    FO.fold_inputs(spec, seqs, full, cache=tmp_path / "structures")
    some = tmp_path / "some.json"
    FO.fold_inputs(spec, seqs, some, limit=3, cache=tmp_path / "structures")

    names_full = [e["name"] for e in json.loads(full.read_text())]
    names_some = [e["name"] for e in json.loads(some.read_text())]
    assert len(names_some) == 3
    assert names_some == names_full[:3]


# ------------------------------------------------------- the seeded order

def test_seeded_order_is_a_reproducible_permutation():
    names = [f"d{i}" for i in range(20)]
    first = FO._seeded_order(names, 11)
    assert sorted(first) == sorted(names)
    assert FO._seeded_order(names, 11) == first
    assert FO._seeded_order(names, 12) != first


def test_seeded_order_is_not_file_order():
    """If the budget runs out, the folded subset must not be the first N in
    file order - file order tracks the diffusion batch."""
    names = [f"d{i:03d}" for i in range(100)]
    assert FO._seeded_order(names, 20261214)[:10] != names[:10]


# ----------------------------------------------------------- RF3 outputs

def _prediction_dir(root: Path, example_id: str, *, model: bool = True,
                    early: bool = False, confidences: dict | None = None) -> Path:
    base = root / example_id
    base.mkdir(parents=True, exist_ok=True)
    if early:
        (base / f"{example_id}_ranking_scores.csv").write_text(
            "early_stopped,mean_plddt\nTrue,0.31\n")
    else:
        (base / f"{example_id}_ranking_scores.csv").write_text(
            "seed,sample,ranking_score\n0,0,0.71\n")
    if model:
        (base / f"{example_id}_model.cif").write_text("# placeholder\n")
    if confidences is not None:
        (base / f"{example_id}_summary_confidences.json").write_text(
            json.dumps(confidences))
    return base


def test_find_prediction_distinguishes_its_three_outcomes(tmp_path):
    _prediction_dir(tmp_path, "a__monomer", confidences={"overall_plddt": 0.9})
    _prediction_dir(tmp_path, "b__monomer", model=False, early=True)
    _prediction_dir(tmp_path, "c__monomer", model=False)

    found = FO.find_prediction(tmp_path, "a__monomer")
    assert found["found"] and found["confidences"] is not None

    stopped = FO.find_prediction(tmp_path, "b__monomer")
    assert not stopped["found"] and stopped["early_stopped"]
    assert "pLDDT" in stopped["reason"]

    empty = FO.find_prediction(tmp_path, "c__monomer")
    assert not empty["found"] and not empty["early_stopped"]

    absent = FO.find_prediction(tmp_path, "d__monomer")
    assert not absent["found"] and "no output directory" in absent["reason"]


def test_read_confidences_renames_the_mislabelled_key(tmp_path):
    """RF3 writes per-chain pLDDT under the key `chain_ptm`. It is not pTM."""
    path = tmp_path / "s.json"
    path.write_text(json.dumps({"chain_ptm": [0.91, 0.88], "ptm": 0.6}))
    doc = FO.read_confidences(path)
    assert doc["chain_plddt"] == [0.91, 0.88]
    assert doc["chain_ptm"] == [0.91, 0.88]
    assert doc["ptm"] == 0.6


def test_interface_pae_takes_the_worst_pair():
    doc = {"chain_pair_pae": [[None, 4.0, 19.0], [4.0, None, 6.0],
                              [19.0, 6.0, None]]}
    assert FO.interface_pae(doc) == 19.0


def test_interface_pae_is_none_for_a_monomer():
    assert FO.interface_pae({"chain_pair_pae": [[None]]}) is None
    assert FO.interface_pae({}) is None


# ------------------------------------------------------------ statistics

def test_mann_whitney_matches_scipy_on_a_pinned_case():
    """Pinned against scipy.stats.mannwhitneyu(method='asymptotic',
    use_continuity=True), so the test does not depend on scipy being here."""
    a = [1, 1, 2, 2, 3, 3, 3, 4, 4, 5]
    b = [2, 2, 3, 3, 4, 4, 5, 5, 6, 6]
    less = FO.mann_whitney_u(a, b, alternative="less")
    assert less["U"] == 28.0
    assert less["p"] == pytest.approx(0.049053, abs=1e-6)
    greater = FO.mann_whitney_u(a, b, alternative="greater")
    assert greater["p"] == pytest.approx(0.958278, abs=1e-6)
    both = FO.mann_whitney_u(a, b, alternative="two-sided")
    assert both["p"] == pytest.approx(0.098106, abs=1e-6)


def test_mann_whitney_reports_an_effect_size():
    """A p-value from ten points against a hundred is not a result on its own."""
    out = FO.mann_whitney_u([1, 2, 3], [10, 11, 12], alternative="less")
    assert out["rank_biserial"] == -1.0
    out = FO.mann_whitney_u([10, 11, 12], [1, 2, 3], alternative="less")
    assert out["rank_biserial"] == 1.0


def test_mann_whitney_handles_total_ties():
    out = FO.mann_whitney_u([1, 1, 1], [1, 1, 1])
    assert out["p"] == 1.0 and out["rank_biserial"] == 0.0


def test_mann_whitney_refuses_an_empty_sample():
    with pytest.raises(FO.FoldError):
        FO.mann_whitney_u([], [1, 2, 3])


def test_mann_whitney_refuses_an_unknown_alternative():
    with pytest.raises(FO.FoldError, match="alternative"):
        FO.mann_whitney_u([1, 2], [3, 4], alternative="sideways")


# --------------------------------------------------------- small helpers

def test_backbone_of_strips_the_sequence_suffix():
    assert FO._backbone_of("0_model_3_b0_d2") == "0_model_3"
    assert FO._backbone_of("1_model_10_b1_d11") == "1_model_10"
    assert FO._backbone_of("0_model_3") == "0_model_3"


def test_design_of_strips_the_mode():
    assert FO._design_of("0_model_3_b0_d2__monomer") == "0_model_3_b0_d2"
    assert FO._design_of("0_model_3_b0_d2__complex") == "0_model_3_b0_d2"


def test_scramble_preserves_composition_and_changes_order():
    seq = "ACDEFGHIKLMNPQRSTVWY" * 3
    shuffled = FO.scramble(seq, 7)
    assert sorted(shuffled) == sorted(seq)
    assert shuffled != seq
    assert FO.scramble(seq, 7) == shuffled
    assert FO.scramble(seq, 8) != shuffled


def test_read_fasta_reads_mpnn_style_records(tmp_path):
    path = tmp_path / "d.fa"
    path.write_text(
        ">0_model_0_b0_d0, confidence=0.4312, sequence_recovery=0.2857\n"
        "ACDEFGHIKL\nMNPQRSTVWY\n"
        ">0_model_0_b0_d1, confidence=0.4011\n"
        "WYACDEFGHI\n")
    records = FO.read_fasta(path)
    assert len(records) == 2
    assert records[0][1] == "ACDEFGHIKLMNPQRSTVWY"
    assert records[0][0].startswith("0_model_0_b0_d0")
    assert records[1][1] == "WYACDEFGHI"


# --------------------------------------------------- the target control

def test_groove_rmsd_is_zero_for_a_moved_copy():
    reference = S.parse_pdb(_pdb(
        _chain("A", TARGET_SEQ, (0, 0, 0), serial=1)
        + _chain("B", TARGET_SEQ, (0, 10, 0), serial=200)))
    moved = S.apply_transform(reference, _rotation(1.3),
                              np.array([4.0, 9.0, -2.0]))
    out = FO.groove_rmsd(moved, reference, min_match=100)
    assert out["rmsd_A"] == pytest.approx(0.0, abs=1e-6)
    assert out["aligned_residues"] == 120


def test_groove_rmsd_refuses_too_few_correspondences():
    reference = S.parse_pdb(_pdb(_chain("A", TARGET_SEQ, (0, 0, 0), serial=1)))
    with pytest.raises(FO.FoldError, match="correspondences"):
        FO.groove_rmsd(reference, reference, min_match=1000)


# ------------------------------------------------------------ end to end

def _write_prediction(fold_dir: Path, example_id: str,
                      residues: list[S.Residue], confidences: dict) -> None:
    """An RF3 output directory, in the layout the engine actually writes."""
    base = fold_dir / example_id
    base.mkdir(parents=True, exist_ok=True)
    lines = []
    for i, residue in enumerate(residues):
        ca = residue.ca
        lines.append(
            f"ATOM  {i + 1:5d}  CA  {residue.name} A{i + 1:4d}    "
            f"{ca[0]:8.3f}{ca[1]:8.3f}{ca[2]:8.3f}  1.00  0.00           C")
    (base / f"{example_id}_model.pdb").write_text(_pdb(lines))
    (base / f"{example_id}_ranking_scores.csv").write_text(
        "seed,sample,ranking_score\n0,0,0.7\n")
    (base / f"{example_id}_summary_confidences.json").write_text(
        json.dumps(confidences))


def _binder_only(path: Path) -> list[S.Residue]:
    return S.by_chain(S.read_structure(path))["A"]


def test_score_folds_end_to_end(tmp_path):
    """One sequence that folds, one that does not, and one RF3 gave up on."""
    seqs = tmp_path / "seqs"
    seqs.mkdir()
    folds = tmp_path / "folds"
    folds.mkdir()
    spec = _spec(tmp_path)

    good = _mpnn_design(seqs, "0_model_0_b0_d0", BINDER_SEQ)
    bad = _mpnn_design(seqs, "0_model_0_b0_d1", BINDER_SEQ)
    _mpnn_design(seqs, "0_model_1_b0_d0", BINDER_SEQ)  # no prediction at all

    # Folds: the prediction is the design's own binder, moved. RMSD ~ 0.
    design_binder = _binder_only(good)
    moved = S.apply_transform(design_binder, _rotation(0.7),
                              np.array([12.0, 1.0, -4.0]))
    _write_prediction(folds, "0_model_0_b0_d0__monomer", moved,
                      {"overall_plddt": 0.91, "ptm": 0.82, "iptm": None,
                       "has_clash": False, "ranking_score": 0.82})

    # Does not fold: same sequence, a different shape.
    scattered = [r for r in _helixish(BINDER_SEQ, jitter=3.0, seed=5)]
    _write_prediction(folds, "0_model_0_b0_d1__monomer", scattered,
                      {"overall_plddt": 0.44, "ptm": 0.3, "iptm": None,
                       "has_clash": False, "ranking_score": 0.3})

    # Early stopped: a ranking file saying so and no model.
    stopped = folds / "0_model_1_b0_d0__monomer"
    stopped.mkdir()
    (stopped / "0_model_1_b0_d0__monomer_ranking_scores.csv").write_text(
        "early_stopped,mean_plddt\nTrue,0.22\n")

    report = FO.score_folds(spec, seqs, folds, mode="monomer",
                            cache=tmp_path / "structures")

    assert report["predictions_scored"] == 2
    assert report["predictions_missing"] == 1
    assert report["early_stopped"] == 1
    assert report["folding"] == 1
    assert report["backbones_seen"] == 1
    assert report["backbones_with_a_folding_sequence"] == 1

    rows = {r["design"]: r for r in report["predictions"]}
    # Not exactly zero: a PDB stores coordinates to 0.001 A, so a round trip
    # through one costs about that much. Anything above a hundredth of an
    # angstrom would mean something real had moved.
    assert rows["0_model_0_b0_d0"]["self_consistency_rmsd_A"] == pytest.approx(
        0.0, abs=1e-2)
    assert rows["0_model_0_b0_d0"]["folds"] is True
    assert rows["0_model_0_b0_d1"]["folds"] is False
    assert rows["0_model_0_b0_d1"]["self_consistency_rmsd_A"] > 1.0

    published = spec.parent / "published"
    assert (published / "folds_monomer.json").is_file()
    assert (published / "folds_monomer.csv").is_file()
    header = (published / "folds_monomer.csv").read_text().splitlines()[0]
    assert "self_consistency_rmsd_A" in header and "overall_plddt" in header


def test_a_good_shape_with_a_bad_plddt_does_not_pass(tmp_path):
    """Both criteria, not either. A confidently wrong structure and a
    diffidently right one are different failures and neither is a pass."""
    seqs = tmp_path / "seqs"
    seqs.mkdir()
    folds = tmp_path / "folds"
    folds.mkdir()
    spec = _spec(tmp_path)
    design = _mpnn_design(seqs, "0_model_0_b0_d0", BINDER_SEQ)
    _write_prediction(folds, "0_model_0_b0_d0__monomer", _binder_only(design),
                      {"overall_plddt": 0.62, "ptm": 0.7, "has_clash": False})
    report = FO.score_folds(spec, seqs, folds, cache=tmp_path / "structures")
    row = report["predictions"][0]
    assert row["self_consistency_rmsd_A"] == pytest.approx(0.0, abs=1e-2)
    assert row["overall_plddt"] == 0.62
    assert row["folds"] is False


def test_plddt_on_the_wrong_scale_would_reject_everything(tmp_path):
    """Written as a test because it is the failure that would be silent: RF3
    reports pLDDT on 0-1, so a threshold of 80 rejects every design and the
    campaign reads as 'nothing folded'."""
    spec_path = Path("campaigns/dq8-binder-fold/campaign.yaml")
    spec = yaml.safe_load(spec_path.read_text())
    assert spec["pass_criteria"]["min_overall_plddt"] <= 1.0
    assert "0-1" in spec["pass_criteria"]["plddt_scale_note"]


def test_the_registered_campaign_declares_its_controls():
    """The pilot's two chain-mapping bugs were caught only by a known-answer
    control. A fold campaign without one is a campaign that cannot be wrong."""
    spec = yaml.safe_load(Path("campaigns/dq8-binder-fold/campaign.yaml").read_text())
    controls = spec["controls"]
    for required in ("known_answer_scorer", "fold_target_interpretability",
                     "fold_leak", "scramble_decoy"):
        assert required in controls, required
    assert spec["fold"]["template_selection"].strip().startswith("null")


def test_the_fold_input_carries_no_coordinates(tmp_path):
    """The leak control, asserted rather than measured.

    RF3 will condition on input coordinates for any token flagged
    is_input_file_templated, and at inference that flag is honoured. If a
    coordinate reached the model, every self-consistency RMSD in this campaign
    would collapse towards zero and nothing in the output would say so. The
    guarantee is that there is no coordinate to leak: sequences only, and no
    file path the parser could read a structure from.
    """
    seqs = tmp_path / "seqs"
    seqs.mkdir()
    _mpnn_design(seqs, "0_model_0_b0_d0", BINDER_SEQ)
    spec = _spec(tmp_path)
    out = tmp_path / "in.json"
    FO.fold_inputs(spec, seqs, out, mode="complex", cache=tmp_path / "structures")

    allowed = {"seq", "chain_id", "chain_type"}
    for entry in json.loads(out.read_text()):
        assert set(entry) == {"name", "components"}
        for component in entry["components"]:
            assert set(component) <= allowed, set(component) - allowed
            # `path` would make atomworks read a structure; `smiles`, `inchi`
            # and `ccd_code` are the other component kinds and none belongs
            # here. Any of them would be a different input than registered.
            for forbidden in ("path", "smiles", "inchi", "ccd_code",
                              "template_selection", "coords", "coord"):
                assert forbidden not in component
    assert "ATOM" not in out.read_text()


def test_the_registered_campaign_keeps_templates_off():
    spec = yaml.safe_load(Path("campaigns/dq8-binder-fold/campaign.yaml").read_text())
    assert "null" in spec["fold"]["template_selection"]
    assert "coordinate" in spec["controls"]["fold_leak"]


def test_design_stem_handles_double_suffixes():
    """Path.stem leaves `.cif` behind on `0_model_4.cif.gz`, and the join
    between the geometry table and the fold table would then match nothing."""
    assert FO.design_stem("0_model_4.cif.gz") == "0_model_4"
    assert FO.design_stem("/a/b/0_model_4.cif") == "0_model_4"
    assert FO.design_stem("0_model_4.pdb") == "0_model_4"
    assert FO.design_stem("0_model_4") == "0_model_4"


def test_survivors_needs_both_criteria(tmp_path):
    published = tmp_path / "campaign" / "published"
    published.mkdir(parents=True)
    (tmp_path / "campaign" / "campaign.yaml").write_text("name: x\n")
    (published / "designs.json").write_text(json.dumps({"designs": [
        {"design": "0_model_0.cif.gz", "passes": True},
        {"design": "0_model_1.cif.gz", "passes": False},
    ]}))
    (published / "folds_monomer.json").write_text(json.dumps({"predictions": [
        {"design": "0_model_0_b0_d0", "backbone": "0_model_0", "folds": True},
        {"design": "0_model_0_b0_d1", "backbone": "0_model_0", "folds": False},
        {"design": "0_model_1_b0_d0", "backbone": "0_model_1", "folds": True},
    ]}))
    out = FO.survivors(tmp_path / "campaign" / "campaign.yaml")
    # Folds and its backbone passes -> in. Folds but its backbone does not -> out.
    # Backbone passes but it does not fold -> out.
    assert out["designs"] == ["0_model_0_b0_d0"]
    assert out["count"] == 1
    assert out["backbones_passing_geometry"] == 1
    assert out["sequences_folding"] == 2


def test_survivors_refuses_before_both_arms_are_scored(tmp_path):
    published = tmp_path / "campaign" / "published"
    published.mkdir(parents=True)
    (tmp_path / "campaign" / "campaign.yaml").write_text("name: x\n")
    (published / "designs.json").write_text(json.dumps({"designs": []}))
    with pytest.raises(FO.FoldError, match="folds_monomer.json"):
        FO.survivors(tmp_path / "campaign" / "campaign.yaml")


# ---------------------------------------------- the complex arm's own gate
# Three of this campaign's registered pass criteria - ipTM, the worst
# binder-to-target PAE, and the requirement that the PREDICTED complex itself
# clear coverage and specificity - apply only to the complex arm. They sat in
# campaign.yaml for a day with no code reading them: score_folds put ipTM and
# the interface PAE in every row as columns and never compared either with its
# threshold. A run would have reported "0 passing" for the right reason and
# the criteria would still have been unimplemented.


def _complex_spec(tmp_path: Path, **crit) -> Path:
    """A campaign with a footprint file and the complex arm's thresholds."""
    spec_path = _spec(tmp_path)
    spec = yaml.safe_load(spec_path.read_text())
    reference = S.parse_pdb((tmp_path / "structures" / "TST.pdb").read_text())
    by = S.by_chain(reference)
    groove = (by["A"][:60] + by["B"][:60] + by["C"])
    footprint = tmp_path / "footprint.json"
    # The footprint is the stretch of the alpha chain the binder sits over.
    footprint.write_text(json.dumps({"residues": [
        f"{r.chain}/{r.resid}/{r.name}" for r in groove[:12]]}))
    spec["inherits"] = {"footprint_file": str(footprint)}
    spec["pass_criteria"].update({
        "min_coverage_A2": 1.0, "min_specificity": 0.0, "max_hard_clashes": 0,
        "min_iptm": 0.50, "max_interface_pae_A": 10.0,
        "predicted_complex_must_clear_geometry": True,
    })
    spec["pass_criteria"].update(crit)
    root = spec_path.parent
    (root / "campaign.yaml").write_text(yaml.safe_dump(spec, sort_keys=True))
    from dq8screen import footprint as F
    digest = __import__("hashlib").sha256(F._canonical(spec).encode()).hexdigest()
    (root / "published" / "campaign.registered.json").write_text(json.dumps({
        "campaign_id": f"test-fold-{digest[:12]}",
        "definition_sha256": digest, "definition": spec}))
    return spec_path


def _write_complex_prediction(fold_dir: Path, example_id: str,
                              binder_origin, confidences: dict) -> None:
    """RF3's complex output: the binder plus the three target chains.

    Written in a rotated, translated frame, because RF3 predicts in its own
    frame and the scorer has to recover the reference frame by sequence rather
    than be handed it.
    """
    lines = (_chain("B", TARGET_SEQ, (0, 0, 0), serial=1)
             + _chain("C", TARGET_SEQ, (0, 10, 0), serial=200)
             + _chain("D", TARGET_SEQ[:14], (0, 20, 0), serial=400)
             + _chain("A", BINDER_SEQ, binder_origin, serial=600))
    moved = S.apply_transform(S.parse_pdb(_pdb(lines)), _rotation(1.1),
                              np.array([30.0, -7.0, 2.0]))
    base = fold_dir / example_id
    base.mkdir(parents=True, exist_ok=True)
    out = []
    for i, residue in enumerate(moved):
        ca = residue.ca
        out.append(
            f"ATOM  {i + 1:5d}  CA  {residue.name} {residue.chain}{i + 1:4d}    "
            f"{ca[0]:8.3f}{ca[1]:8.3f}{ca[2]:8.3f}  1.00  0.00           C")
    (base / f"{example_id}_model.pdb").write_text(_pdb(out))
    (base / f"{example_id}_summary_confidences.json").write_text(
        json.dumps(confidences))


def _conf(iptm: float, pae: float, plddt: float = 0.91) -> dict:
    return {"overall_plddt": plddt, "ptm": 0.8, "iptm": iptm,
            "has_clash": False, "ranking_score": 0.8,
            "chain_pair_pae": [[None, pae, 3.0, 4.0],
                               [pae, None, 3.0, 4.0],
                               [3.0, 3.0, None, 3.0],
                               [4.0, 4.0, 3.0, None]]}


def _complex_run(tmp_path: Path, cases: dict, **crit) -> dict:
    seqs = tmp_path / "seqs"
    seqs.mkdir(exist_ok=True)
    folds = tmp_path / "folds_complex"
    folds.mkdir(exist_ok=True)
    spec = _complex_spec(tmp_path, **crit)
    for name, (origin, conf) in cases.items():
        _mpnn_design(seqs, name, BINDER_SEQ)
        _write_complex_prediction(folds, f"{name}__complex", origin, conf)
    return FO.score_folds(spec, seqs, folds, mode="complex",
                          cache=tmp_path / "structures")


ON_THE_PATCH = (0, 3.0, 3.0)      # close enough to bury area, no clash
BURIED_IN_IT = (0, 0.0, 0.4)      # inside the target: clashes


def test_the_complex_arm_applies_all_four_registered_criteria(tmp_path):
    """Every one of them can fail on its own, and all of them are conjunctive."""
    report = _complex_run(tmp_path, {
        "0_model_0_b0_d0": (ON_THE_PATCH, _conf(0.80, 6.0)),   # passes
        "0_model_0_b0_d1": (ON_THE_PATCH, _conf(0.20, 6.0)),   # ipTM too low
        "0_model_0_b0_d2": (ON_THE_PATCH, _conf(0.80, 19.0)),  # PAE too high
        "0_model_0_b0_d3": (BURIED_IN_IT, _conf(0.80, 6.0)),   # clashes
        "0_model_0_b0_d4": (ON_THE_PATCH, _conf(0.80, 6.0, plddt=0.40)),
    })
    rows = {r["design"]: r for r in report["predictions"]}
    assert report["predictions_scored"] == 5

    good = rows["0_model_0_b0_d0"]
    assert good["predicted_coverage_A2"] > 0
    assert good["predicted_clashes_full_structure"] == 0
    assert good["predicted_complex_clears_geometry"] is True
    assert good["iptm_ok"] is True and good["interface_pae_ok"] is True
    assert good["folds"] is True

    low_iptm = rows["0_model_0_b0_d1"]
    assert low_iptm["iptm_ok"] is False
    assert low_iptm["predicted_complex_clears_geometry"] is True
    assert low_iptm["folds"] is False

    bad_pae = rows["0_model_0_b0_d2"]
    assert bad_pae["interface_pae_ok"] is False
    assert bad_pae["iptm_ok"] is True
    assert bad_pae["folds"] is False

    clashing = rows["0_model_0_b0_d3"]
    assert clashing["predicted_clashes_full_structure"] > 0
    assert clashing["predicted_complex_clears_geometry"] is False
    assert clashing["folds"] is False

    # And the fold criteria still bite in this arm.
    assert rows["0_model_0_b0_d4"]["folds"] is False
    assert report["folding"] == 1


def test_the_complex_arm_recovers_the_frame_it_was_given(tmp_path):
    """The prediction is written rotated and translated. If the frame were not
    recovered the binder would be measured somewhere off the target and every
    coverage would be zero, with no error raised."""
    report = _complex_run(tmp_path, {
        "0_model_0_b0_d0": (ON_THE_PATCH, _conf(0.80, 6.0))})
    row = report["predictions"][0]
    assert row["predicted_frame_rmsd_A"] == pytest.approx(0.0, abs=1e-2)
    assert row["predicted_coverage_A2"] > 0


def test_a_predicted_complex_that_misses_the_footprint_fails_on_coverage(tmp_path):
    """Nothing in the monomer arm can catch this: the sequence folds, the
    model is confident, and the binder is simply not on the patch."""
    report = _complex_run(tmp_path, {
        "0_model_0_b0_d0": ((0, 40.0, 40.0), _conf(0.80, 6.0))},
        min_coverage_A2=1.0)
    row = report["predictions"][0]
    assert row["self_consistency_rmsd_A"] == pytest.approx(0.0, abs=1e-2)
    assert row["predicted_coverage_A2"] == 0.0
    assert row["predicted_complex_clears_geometry"] is False
    assert row["folds"] is False


def test_the_monomer_arm_says_which_criteria_it_did_not_apply(tmp_path):
    """A monomer has no target in it, so ipTM, the interface PAE and the
    geometry of the predicted complex cannot be judged there. The report says
    so rather than leaving a reader to assume every registered criterion was
    checked."""
    seqs = tmp_path / "seqs"
    seqs.mkdir()
    folds = tmp_path / "folds"
    folds.mkdir()
    spec = _complex_spec(tmp_path)
    good = _mpnn_design(seqs, "0_model_0_b0_d0", BINDER_SEQ)
    _write_prediction(folds, "0_model_0_b0_d0__monomer",
                      _binder_only(good),
                      {"overall_plddt": 0.91, "ptm": 0.8, "iptm": None,
                       "has_clash": False, "ranking_score": 0.8})
    report = FO.score_folds(spec, seqs, folds, mode="monomer",
                            cache=tmp_path / "structures")
    assert report["thresholds"]["not_applied_in_this_arm"] == [
        "min_iptm", "max_interface_pae_A",
        "predicted_complex_must_clear_geometry"]
    row = report["predictions"][0]
    assert "predicted_coverage_A2" not in row
    assert row["folds"] is True


# ------------------------------------------------------- the decoy control
# The campaign registers ten composition-preserving shuffles through the same
# monomer path, and reads the control off how many clear the filter. The
# scrambles were being folded and never scored: the run produced ten
# predictions and no verdict, and the control the peptide track was saved by
# would have been reported as "run".


def test_scramble_consistency_is_positional_and_exact():
    binder = _helixish(BINDER_SEQ, seed=1)
    moved = S.apply_transform(binder, _rotation(0.9), np.array([4.0, -2.0, 7.0]))
    got = FO.scramble_consistency(moved, binder)
    assert got["rmsd_A"] == pytest.approx(0.0, abs=1e-6)
    assert got["aligned_residues"] == len(BINDER_SEQ)
    assert got["identity"] is None


def test_scramble_consistency_refuses_a_different_length():
    binder = _helixish(BINDER_SEQ, seed=1)
    with pytest.raises(FO.FoldError, match="same length"):
        FO.scramble_consistency(binder[:-3], binder)


def test_an_alignment_would_not_survive_a_shuffle():
    """Why the decoy gets a positional rule and not self_consistency's.

    The decoy's sequence is a permutation of the design's, so a global
    alignment of the two finds only what the shuffle left collinear. On this
    sequence it falls under the minimum overlap and self_consistency refuses -
    the control would return an error instead of a number, for every decoy
    unlucky enough to shuffle badly, and a number for the rest. Two different
    correspondence rules inside one control is worse than either.
    """
    design = _helixish(BINDER_SEQ, seed=1)
    shuffled = FO.scramble(BINDER_SEQ, 20261214)
    assert sorted(shuffled) == sorted(BINDER_SEQ)
    prediction = _helixish(shuffled, seed=1)
    with pytest.raises(FO.FoldError):
        FO.self_consistency(prediction, design)
    # The positional rule gives the same answer it would for any decoy.
    assert FO.scramble_consistency(prediction, design)["rmsd_A"] == pytest.approx(
        0.0, abs=1e-6)


def _decoy_run(tmp_path: Path, plddts: list[float], jitters: list[float]) -> dict:
    seqs = tmp_path / "seqs"
    seqs.mkdir(exist_ok=True)
    folds = tmp_path / "folds_scramble"
    folds.mkdir(exist_ok=True)
    spec = _spec(tmp_path)
    for i, (plddt, jitter) in enumerate(zip(plddts, jitters)):
        name = f"0_model_{i}_b0_d0"
        design = _mpnn_design(seqs, name, BINDER_SEQ)
        binder = _binder_only(design)
        shape = (binder if jitter == 0.0
                 else _helixish(BINDER_SEQ, jitter=jitter, seed=i + 2))
        _write_prediction(folds, f"{name}__scramble", shape,
                          {"overall_plddt": plddt, "ptm": 0.5, "iptm": None,
                           "has_clash": False, "ranking_score": 0.5})
    return FO.score_folds(spec, seqs, folds, mode="scramble",
                          cache=tmp_path / "structures")


def test_the_decoy_control_states_its_verdict(tmp_path):
    """One decoy clearing the filter is within the registered limit."""
    report = _decoy_run(tmp_path,
                        plddts=[0.91] + [0.30] * 9,
                        jitters=[0.0] + [4.0] * 9)
    assert report["predictions_scored"] == 10
    decoy = report["decoy"]
    assert decoy["scrambles_scored"] == 10
    assert decoy["scrambles_clearing_the_filter"] == 1
    assert decoy["filter_discriminates"] is True
    assert "caveat" not in decoy


def test_the_decoy_control_fails_when_the_filter_passes_shuffles(tmp_path):
    """Two of ten is over the limit, and the verdict says so rather than
    leaving a table of ten rows for a reader to judge."""
    report = _decoy_run(tmp_path,
                        plddts=[0.91, 0.88] + [0.30] * 8,
                        jitters=[0.0, 0.0] + [4.0] * 8)
    decoy = report["decoy"]
    assert decoy["scrambles_clearing_the_filter"] == 2
    assert decoy["filter_discriminates"] is False


def test_the_decoy_control_says_when_it_did_not_get_ten(tmp_path):
    report = _decoy_run(tmp_path, plddts=[0.30] * 4, jitters=[4.0] * 4)
    assert "caveat" in report["decoy"]
    assert "ten" in report["decoy"]["caveat"]


def test_score_folds_refuses_an_unknown_mode(tmp_path):
    spec = _spec(tmp_path)
    with pytest.raises(FO.FoldError, match="monomer, complex or scramble"):
        FO.score_folds(spec, tmp_path, tmp_path, mode="dimer")
