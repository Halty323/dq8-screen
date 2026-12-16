"""Track B's objective function and the machinery that calibrated it.

The tests that matter most here are the two about the size trap. This project
has twice shipped a model that optimised a bulk physical property instead of
the thing it was supposed to measure, so the claim that coverage-and-
specificity cannot be won by being large needs to be a test and not a comment.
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

from dq8screen import footprint as F  # noqa: E402
from dq8screen import structure as S  # noqa: E402
from test_structure import atom  # noqa: E402


def _pdb(lines: list[str]) -> str:
    return "\n".join(lines) + "\nEND\n"


def _grid(chain: str, nx: int, ny: int, z: float, spacing: float = 3.8,
          start: int = 1, resname: str = "ALA") -> list[str]:
    """A flat sheet of single-atom residues, as a stand-in for a surface."""
    out, n = [], start
    for i in range(nx):
        for j in range(ny):
            out.append(atom(n, "CA", resname, chain, n, i * spacing,
                            j * spacing, z))
            n += 1
    return out


# ------------------------------------------------------------- numbering

@pytest.mark.parametrize("resid,want", [
    ("5", 5), ("-27", -27), ("9A", 9), ("-3B", -3), ("102", 102)])
def test_residue_numbers_ignore_insertion_codes_and_keep_signs(resid, want):
    assert F._resseq(resid) == want


def test_an_unreadable_residue_id_is_an_error_not_a_zero():
    with pytest.raises(F.FootprintError):
        F._resseq("X")
    with pytest.raises(F.FootprintError):
        F._resseq("-")


def test_jaccard_edges():
    assert F._jaccard(set(), set()) == 1.0
    assert F._jaccard({1, 2}, {1, 2}) == 1.0
    assert F._jaccard({1, 2}, {3}) == 0.0
    assert F._jaccard({1, 2, 3}, {2, 3, 4}) == 0.5


# -------------------------------------------------- the objective function

def test_a_candidate_that_covers_the_footprint_scores_high_on_both():
    surface = S.parse_pdb(_pdb(_grid("A", 6, 6, 0.0)))
    # Footprint: the middle 2x2 of the sheet.
    labels = [f"{r.chain}/{r.resid}/{r.name}" for r in surface]
    fp = [i for i, r in enumerate(surface)
          if 2 <= round(r.coords[0][0] / 3.8) <= 3
          and 2 <= round(r.coords[0][1] / 3.8) <= 3]
    # A lid exactly over that 2x2, 4 A above.
    lid = S.parse_pdb(_pdb([
        atom(900 + k, "CA", "GLY", "Z", 900 + k, i * 3.8, j * 3.8, 4.0)
        for k, (i, j) in enumerate([(2, 2), (2, 3), (3, 2), (3, 3)])]))
    free = S.residue_sasa(surface, n_points=512)
    sc = F.score_pose(surface, fp, lid, n_points=512, free=free)
    assert sc["coverage_A2"] > 0
    assert sc["specificity"] > 0.5
    assert sc["hard_clashes"] == 0
    assert len(labels) == 36


def test_a_large_indiscriminate_candidate_loses_on_specificity():
    """The size trap, as a test.

    Two candidates over the same small footprint: a lid the size of the
    footprint, and a sheet covering the whole surface. The big one buries more
    area in absolute terms - it wins on coverage - and must lose badly on
    specificity. That is the property the objective relies on.
    """
    surface = S.parse_pdb(_pdb(_grid("A", 7, 7, 0.0)))
    fp = [i for i, r in enumerate(surface)
          if 3 == round(r.coords[0][0] / 3.8) and 3 == round(r.coords[0][1] / 3.8)]
    small = S.parse_pdb(_pdb([atom(900, "CA", "GLY", "Z", 900, 3 * 3.8,
                                   3 * 3.8, 4.0)]))
    big = S.parse_pdb(_pdb(_grid("Z", 7, 7, 4.0, start=900)))
    free = S.residue_sasa(surface, n_points=512)
    a = F.score_pose(surface, fp, small, n_points=512, free=free)
    b = F.score_pose(surface, fp, big, n_points=512, free=free)
    assert b["coverage_A2"] >= a["coverage_A2"]        # bigger buries more
    assert b["specificity"] < a["specificity"] / 3     # and is punished for it
    assert b["off_footprint_buried_A2"] > b["coverage_A2"]


def test_a_candidate_that_is_nowhere_near_scores_zero_without_dividing_by_zero():
    surface = S.parse_pdb(_pdb(_grid("A", 4, 4, 0.0)))
    far = S.parse_pdb(_pdb([atom(900, "CA", "GLY", "Z", 900, 500, 500, 500)]))
    sc = F.score_pose(surface, [0, 1], far, n_points=256)
    assert sc["coverage_A2"] == 0.0
    assert sc["specificity"] == 0.0
    assert sc["hard_clashes"] == 0


def test_clashes_are_counted():
    surface = S.parse_pdb(_pdb(_grid("A", 3, 3, 0.0)))
    on_top = S.parse_pdb(_pdb([atom(900, "CA", "GLY", "Z", 900, 0.0, 0.0, 1.0)]))
    sc = F.score_pose(surface, [0], on_top, n_points=256)
    assert sc["hard_clashes"] >= 1


def test_count_clashes_agrees_with_score_pose_exactly():
    """score_designs wants the clash count against the full structure and
    nothing else from it. It used to get that by calling score_pose, which
    recomputed the whole structure's free surface area once per design and
    threw the answer away - two thirds of the time a design took to score. The
    two must give the same count, at every distance, or the speed-up has moved
    a number.
    """
    surface = S.parse_pdb(_pdb(_grid("A", 5, 5, 0.0)))
    for z in (0.5, 1.0, 2.0, 2.3, 4.0, 40.0):
        candidate = S.parse_pdb(_pdb(
            [atom(900 + i, "CA", "GLY", "Z", 900 + i, 3.8 * i, 0.0, z)
             for i in range(3)]))
        for distance in (1.0, 2.2, 3.5):
            sc = F.score_pose(surface, [0], candidate, n_points=32,
                              clash_distance=distance)
            assert F.count_clashes(surface, candidate,
                                   clash_distance=distance) == sc["hard_clashes"]


def test_count_clashes_is_empty_safe():
    surface = S.parse_pdb(_pdb(_grid("A", 3, 3, 0.0)))
    assert F.count_clashes(surface, []) == 0
    assert F.count_clashes([], surface) == 0


def test_candidate_atoms_is_still_reported():
    """It used to be read off the clash calculation's atom table. That table
    moved into count_clashes, and a count of atoms is not something to lose
    quietly from a published row."""
    surface = S.parse_pdb(_pdb(_grid("A", 3, 3, 0.0)))
    candidate = S.parse_pdb(_pdb(
        [atom(900 + i, "CA", "GLY", "Z", 900 + i, 3.8 * i, 0.0, 6.0)
         for i in range(4)]))
    sc = F.score_pose(surface, [0], candidate, n_points=32)
    assert sc["candidate_atoms"] == 4
    assert sc["candidate_residues"] == 4


def test_the_near_residue_shortcut_matches_the_full_calculation():
    """The speed-up must not change a single number.

    score_pose only recomputes SASA for residues within 8 A of the candidate.
    That is what makes a thousand-pose null affordable here, so it is worth a
    regression test against the straightforward calculation.
    """
    surface = S.parse_pdb(_pdb(_grid("A", 6, 6, 0.0)))
    lid = S.parse_pdb(_pdb(_grid("Z", 2, 2, 4.2, start=900)))
    free = S.residue_sasa(surface, n_points=512)
    bound_full = S.residue_sasa(surface, n_points=512, context=lid)
    buried_full = free - bound_full
    fp = list(range(len(surface)))
    sc = F.score_pose(surface, fp, lid, n_points=512, free=free)
    assert sc["total_buried_A2"] == pytest.approx(float(buried_full.sum()), abs=0.05)


def test_score_design_refuses_a_mismatched_frame(tmp_path):
    target = tmp_path / "t.pdb"
    target.write_text(_pdb(_grid("A", 3, 3, 0.0)))
    design = tmp_path / "d.pdb"
    design.write_text(_pdb([atom(900, "CA", "GLY", "Z", 900, 0, 0, 5)]))
    fpj = tmp_path / "fp.json"
    fpj.write_text(json.dumps({"frame": "1JK8",
                               "residues": ["A/1/ALA", "Q/999/TRP"]}))
    with pytest.raises(F.FootprintError, match="not in"):
        F.score_design(target, design, fpj)


# ------------------------------------------------------------ pose placing

def test_random_rotations_are_proper_rotations():
    rng = np.random.default_rng(7)
    for _ in range(25):
        r = F.random_rotation(rng)
        assert np.allclose(r @ r.T, np.eye(3), atol=1e-12)
        assert np.linalg.det(r) == pytest.approx(1.0, abs=1e-12)


def test_contact_offset_lands_exactly_on_the_touch_distance():
    rng = np.random.default_rng(11)
    mobile = rng.normal(size=(40, 3)) * 5
    fixed = rng.normal(size=(150, 3)) * 8
    start = np.array([0.0, 0.0, 0.0])
    normal = np.array([0.0, 0.0, 1.0])
    s = F.contact_offset(mobile, fixed, start, normal, 3.2)
    placed = mobile + start + normal * s
    d = np.sqrt(((placed[:, None, :] - fixed[None, :, :]) ** 2).sum(axis=2)).min()
    assert d == pytest.approx(3.2, abs=1e-6)
    # Pushing in further must break the contact distance.
    closer = mobile + start + normal * (s - 0.3)
    d2 = np.sqrt(((closer[:, None, :] - fixed[None, :, :]) ** 2).sum(axis=2)).min()
    assert d2 < 3.2


def test_contact_offset_is_none_when_nothing_can_ever_touch():
    mobile = np.zeros((1, 3))
    fixed = np.array([[0.0, 100.0, 0.0]])  # 100 A off the slide axis
    assert F.contact_offset(mobile, fixed, np.zeros(3),
                            np.array([0.0, 0.0, 1.0]), 3.2) is None


def test_a_placed_random_pose_is_seated_against_the_surface():
    surface = S.parse_pdb(_pdb(_grid("A", 8, 8, 0.0)))
    coords, _, _ = S.atom_table(surface)
    blob = S.parse_pdb(_pdb(_grid("Z", 3, 3, 0.0, start=900)))
    centroid = coords.mean(axis=0)
    fp_centroid = centroid + np.array([0.0, 0.0, 0.0])
    rng = np.random.default_rng(5)
    seated = 0
    for _ in range(20):
        pose = F.place_random_pose(blob, coords, fp_centroid + np.array([0, 0, 1.0]),
                                   centroid, rng, touch=3.2)
        if pose is None:
            continue
        seated += 1
        pc, _, _ = S.atom_table(pose)
        d = np.sqrt(((pc[:, None, :] - coords[None, :, :]) ** 2).sum(axis=2)).min()
        assert d == pytest.approx(3.2, abs=1e-4)
    assert seated >= 15


# ----------------------------------------------------- patch growing / null

def test_a_grown_patch_is_the_right_size_and_contiguous():
    ca = np.array([[i * 3.8, 0.0, 0.0] for i in range(10)])
    patch = F._grow_patch(4, 5, list(range(10)), ca)
    assert len(patch) == 5
    # Grown from 4 outward, so it must be a run containing 4.
    assert 4 in patch
    assert max(patch) - min(patch) == 4


def test_grow_patch_cannot_exceed_the_pool():
    ca = np.array([[0.0, 0, 0], [3.8, 0, 0]])
    assert F._grow_patch(0, 9, [0, 1], ca) == {0, 1}


def test_null_overlap_is_reproducible_and_bounded():
    ca = np.array([[i * 3.0, j * 3.0, 0.0] for i in range(8) for j in range(8)])
    pool = list(range(len(ca)))
    a = F.null_overlap([10, 10, 10], pool, ca, pool, 25, 1)
    b = F.null_overlap([10, 10, 10], pool, ca, pool, 25, 1)
    assert a == b
    assert 0.0 <= a["mean"] <= 1.0
    assert a["p95"] >= a["mean"]
    # Same seed, different draw count, must not be identical by accident.
    assert F.null_overlap([10, 10, 10], pool, ca, pool, 25, 2) != a


# ----------------------------------------------------------- registration

def test_a_changed_campaign_is_refused_not_silently_rerun(tmp_path):
    spec = {
        "name": "toy", "question": "q",
        "reference": {"pdb_id": "XXXX", "alpha_chain": "A", "beta_chain": "B",
                      "peptide_chain": "C",
                      "groove_domains": {"alpha1": [1, 84], "beta1": [1, 95]}},
        "interfaces": [], "method": {}, "controls": {}, "pass_criteria": {},
    }
    root = tmp_path / "toy"
    root.mkdir()
    (root / "published").mkdir()
    (root / "published" / "campaign.registered.json").write_text(json.dumps(
        {"campaign_id": "toy-deadbeef0000", "definition_sha256": "0" * 64,
         "definition": spec}))
    (root / "campaign.yaml").write_text(yaml.safe_dump(spec))
    with pytest.raises(F.FootprintError, match="append-only"):
        F.run(root / "campaign.yaml")


# ----------------------------------------------- the watch parameter
#
# score_pose has always computed a per-residue buried area and summed it away.
# dq8-binder-exposed asks where the off-footprint area lands, which is the same
# arithmetic reported rather than discarded.

def _watch_scene():
    """A 7x7 sheet with a one-residue footprint and a lid over the lot, so
    there is plenty of off-footprint area to partition."""
    surface = S.parse_pdb(_pdb(_grid("A", 7, 7, 0.0)))
    fp = [i for i, r in enumerate(surface)
          if 3 == round(r.coords[0][0] / 3.8) and 3 == round(r.coords[0][1] / 3.8)]
    lid = S.parse_pdb(_pdb(_grid("Z", 7, 7, 4.0, start=900)))
    return surface, fp, lid


def test_watch_sums_the_same_area_score_pose_already_measured():
    """on + off must equal the off-footprint area exactly: they are the same
    numbers partitioned, not a second measurement."""
    surface, fp, lid = _watch_scene()
    watched = [i for i in range(len(surface)) if i not in fp][:8]
    other = [i for i in range(len(surface))
             if i not in set(fp) | set(watched)]
    free = S.residue_sasa(surface, n_points=512)
    plain = F.score_pose(surface, fp, lid, n_points=512, free=free)
    split = F.score_pose(surface, fp, lid, n_points=512, free=free,
                         watch={"on_A2": watched, "off_A2": other})
    assert split["coverage_A2"] == plain["coverage_A2"]
    assert split["specificity"] == plain["specificity"]
    assert split["on_A2"] > 0 and split["off_A2"] > 0
    assert abs((split["on_A2"] + split["off_A2"])
               - plain["off_footprint_buried_A2"]) <= 0.2


def test_watching_nothing_leaves_the_output_unchanged():
    """The published numbers of campaigns 3, 4 and 5 are pinned by content hash
    in later campaigns' definitions, so this function's output has to be
    identical, keys and order included, when no watch is asked for."""
    surface, fp, lid = _watch_scene()
    free = S.residue_sasa(surface, n_points=256)
    a = F.score_pose(surface, fp, lid, n_points=256, free=free)
    b = F.score_pose(surface, fp, lid, n_points=256, free=free, watch={})
    assert a == b
    assert list(a) == list(b)


def test_a_watch_name_cannot_overwrite_a_measured_field():
    surface, fp, lid = _watch_scene()
    with pytest.raises(F.FootprintError, match="would overwrite"):
        F.score_pose(surface, fp, lid, n_points=64,
                     watch={"specificity": [2]})
