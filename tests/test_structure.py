"""Geometry primitives, checked against values that are known independently.

The point of testing these against analytic answers rather than against each
other is that Track B's whole objective function rests on them. If the SASA is
wrong by a few per cent, every design ranking is wrong by a few per cent and
nothing downstream would reveal it.
"""

from __future__ import annotations

import math
import sys
from pathlib import Path

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from dq8screen import structure as S  # noqa: E402


def _pdb(lines: list[str]) -> str:
    return "\n".join(lines) + "\nEND\n"


def atom(serial, name, resname, chain, resid, x, y, z, element="C",
         altloc=" ", icode=" "):
    return (f"ATOM  {serial:>5} {name:<4}{altloc}{resname:>3} {chain}"
            f"{resid:>4}{icode}   {x:>8.3f}{y:>8.3f}{z:>8.3f}  1.00  0.00"
            f"          {element:>2}")


# ------------------------------------------------------------------- SASA

def test_isolated_atom_sasa_matches_the_sphere_it_is():
    r = 1.70
    got = S.sasa(np.zeros((1, 3)), np.array([r]), n_points=4096)[0]
    want = 4 * math.pi * (r + S.PROBE_RADIUS) ** 2
    assert got == pytest.approx(want, rel=1e-9)


def test_two_overlapping_atoms_match_the_spherical_cap_formula():
    # Each inflated sphere loses exactly one cap of height R - d/2.
    d, r = 3.0, 1.70
    big = r + S.PROBE_RADIUS
    coords = np.array([[0.0, 0, 0], [d, 0, 0]])
    got = S.sasa(coords, np.array([r, r]), n_points=16384)
    want = 4 * math.pi * big**2 - 2 * math.pi * big * (big - d / 2)
    assert got[0] == pytest.approx(want, rel=2e-3)
    assert got[1] == pytest.approx(want, rel=2e-3)


def test_fully_engulfed_atom_has_no_accessible_surface():
    # A tiny atom at the centre of a large one.
    coords = np.array([[0.0, 0, 0], [0.0, 0, 0]])
    got = S.sasa(coords, np.array([0.1, 5.0]), n_points=1024)
    assert got[0] == 0.0


def test_subset_only_computes_the_atoms_asked_for():
    coords = np.array([[0.0, 0, 0], [10.0, 0, 0]])
    radii = np.array([1.7, 1.7])
    got = S.sasa(coords, radii, n_points=512, subset=np.array([1]))
    assert got[0] == 0.0
    assert got[1] > 100.0


def test_context_can_only_reduce_sasa():
    res = S.parse_pdb(_pdb([
        atom(1, "CA", "ALA", "A", 1, 0, 0, 0),
        atom(2, "CB", "ALA", "A", 1, 1.5, 0, 0),
    ]))
    ctx = S.parse_pdb(_pdb([atom(3, "CA", "GLY", "Z", 1, 0, 3.2, 0)]))
    free = S.residue_sasa(res, n_points=1024)
    bound = S.residue_sasa(res, n_points=1024, context=ctx)
    assert bound[0] < free[0]
    assert bound[0] > 0


# --------------------------------------------------------------- Kabsch

def test_kabsch_recovers_a_known_rotation_and_translation():
    rng = np.random.default_rng(0)
    p = rng.normal(size=(30, 3)) * 8
    ang = 0.7
    rot = np.array([[math.cos(ang), -math.sin(ang), 0],
                    [math.sin(ang), math.cos(ang), 0], [0, 0, 1]])
    q = p @ rot.T + np.array([3.0, -2.0, 5.0])
    r, t, rmsd = S.kabsch(p, q)
    assert rmsd == pytest.approx(0.0, abs=1e-9)
    assert np.allclose(p @ r + t, q, atol=1e-9)


def test_kabsch_refuses_to_use_a_reflection():
    # A mirrored copy cannot be fitted by a proper rotation, and a det=-1
    # solution would fit it perfectly. It must not.
    rng = np.random.default_rng(1)
    p = rng.normal(size=(30, 3)) * 8
    q = p.copy()
    q[:, 2] *= -1.0
    _, _, rmsd = S.kabsch(p, q)
    assert rmsd > 1.0


def test_kabsch_rejects_degenerate_input():
    with pytest.raises(S.StructureError):
        S.kabsch(np.zeros((2, 3)), np.zeros((2, 3)))
    with pytest.raises(S.StructureError):
        S.kabsch(np.zeros((5, 3)), np.zeros((4, 3)))


# ------------------------------------------------------------- alignment

def test_alignment_finds_an_offset():
    pairs = S.matched_pairs("ACDEFGHIK", "XXACDEFGHIK")
    assert pairs == [(i, i + 2) for i in range(9)]


def test_matched_pairs_drops_mismatched_positions():
    # A single substitution must be left out rather than aligned through.
    pairs = S.matched_pairs("ACDEFG", "ACDWFG")
    assert (3, 3) not in pairs
    assert (2, 2) in pairs and (4, 4) in pairs


def test_alignment_handles_an_internal_deletion():
    pairs = dict(S.matched_pairs("ACDEFGHIK", "ACDHIK"))
    assert pairs[0] == 0 and pairs[1] == 1 and pairs[2] == 2
    assert pairs[6] == 3  # H after the gap


# --------------------------------------------------------------- parsing

def test_parsing_keeps_one_altloc_drops_hydrogens_and_stops_at_endmdl():
    text = _pdb([
        atom(1, "N", "ALA", "A", 1, 0, 0, 0, "N"),
        atom(2, "CA", "ALA", "A", 1, 1, 0, 0, "C", altloc="A"),
        atom(3, "CA", "ALA", "A", 1, 9, 9, 9, "C", altloc="B"),
        atom(4, "HA", "ALA", "A", 1, 2, 0, 0, "H"),
        "HETATM    5  O   HOH A   2       5.000   0.000   0.000  1.00  0.00   O",
        "ENDMDL",
        atom(6, "CA", "GLY", "A", 3, 0, 0, 0),
    ])
    res = S.parse_pdb(text)
    assert len(res) == 1
    assert res[0].atom_names == ("N", "CA")
    assert np.allclose(res[0].ca, [1, 0, 0])


def test_insertion_codes_make_separate_residues():
    res = S.parse_pdb(_pdb([
        atom(1, "CA", "GLY", "A", 9, 0, 0, 0),
        atom(2, "CA", "SER", "A", 9, 1, 0, 0, icode="A"),
        atom(3, "CA", "VAL", "A", 10, 2, 0, 0),
    ]))
    assert [r.resid for r in res] == ["9", "9A", "10"]
    assert S.sequence(res) == "GSV"


def test_modified_residues_map_to_their_parent():
    res = S.parse_pdb(_pdb([atom(1, "CA", "MSE", "A", 1, 0, 0, 0)]))
    assert S.sequence(res) == "M"


def test_chain_filter_and_empty_parse():
    text = _pdb([atom(1, "CA", "GLY", "A", 1, 0, 0, 0),
                 atom(2, "CA", "GLY", "B", 1, 5, 0, 0)])
    assert len(S.parse_pdb(text, chains={"B"})) == 1
    with pytest.raises(S.StructureError):
        S.parse_pdb(_pdb([]))


def test_radii_follow_the_element_column():
    res = S.parse_pdb(_pdb([
        atom(1, "N", "ALA", "A", 1, 0, 0, 0, "N"),
        atom(2, "SD", "ALA", "A", 1, 1, 0, 0, "S"),
    ]))
    assert list(res[0].radii) == [S.VDW_RADII["N"], S.VDW_RADII["S"]]


# -------------------------------------------------------------- contacts

def test_contacts_are_symmetric_and_respect_the_cutoff():
    a = S.parse_pdb(_pdb([atom(1, "CA", "GLY", "A", 1, 0, 0, 0)]))
    b = S.parse_pdb(_pdb([atom(2, "CA", "GLY", "B", 1, 4.0, 0, 0)]))
    hit_a, hit_b = S.contact_residues(a, b, cutoff=4.5)
    assert hit_a == {0} and hit_b == {0}
    assert S.contact_residues(a, b, cutoff=3.5) == (set(), set())


# ----------------------------------------------------------------- mmCIF

def _cif(rows: list[str], columns: list[str] | None = None) -> str:
    cols = columns or [
        "group_PDB", "id", "type_symbol", "label_atom_id", "label_alt_id",
        "label_comp_id", "label_asym_id", "label_seq_id", "Cartn_x",
        "Cartn_y", "Cartn_z", "pdbx_PDB_model_num"]
    head = "\n".join(f"_atom_site.{c}" for c in cols)
    return f"data_test\n#\nloop_\n{head}\n" + "\n".join(rows) + "\n#\n"


def test_mmcif_without_auth_fields_still_parses():
    """A design written by the diffusion tool need not carry auth_* columns,
    only label_*. Falling back to those is what makes its output readable."""
    res = S.parse_mmcif(_cif([
        "ATOM 1 N N . ALA A 1 0.000 0.000 0.000 1",
        "ATOM 2 C CA . ALA A 1 1.500 0.000 0.000 1",
        "ATOM 3 C CA . GLY A 2 4.000 0.000 0.000 1",
    ]))
    assert S.sequence(res) == "AG"
    assert [r.chain for r in res] == ["A", "A"]
    assert [r.resid for r in res] == ["1", "2"]
    assert np.allclose(res[0].ca, [1.5, 0, 0])


def test_mmcif_stops_after_the_first_model():
    res = S.parse_mmcif(_cif([
        "ATOM 1 C CA . ALA A 1 0.000 0.000 0.000 1",
        "ATOM 2 C CA . GLY A 2 4.000 0.000 0.000 1",
        "ATOM 3 C CA . TRP A 1 9.000 0.000 0.000 2",
    ]))
    assert S.sequence(res) == "AG"


def test_mmcif_drops_hydrogens_waters_and_second_altlocs():
    res = S.parse_mmcif(_cif([
        "ATOM 1 C CA A ALA A 1 1.000 0.000 0.000 1",
        "ATOM 2 C CA B ALA A 1 9.000 9.000 9.000 1",
        "ATOM 3 H HA . ALA A 1 2.000 0.000 0.000 1",
        "HETATM 4 O O . HOH A 2 5.000 0.000 0.000 1",
    ]))
    assert len(res) == 1
    assert res[0].atom_names == ("CA",)
    assert np.allclose(res[0].ca, [1, 0, 0])


def test_mmcif_quoted_atom_names_do_not_break_the_row():
    res = S.parse_mmcif(_cif([
        "ATOM 1 C CA . ALA A 1 0.000 0.000 0.000 1",
        "ATOM 2 C \"C1'\" . ALA A 1 1.000 0.000 0.000 1",
    ]))
    assert res[0].atom_names == ("CA", "C1'")


def test_mmcif_prefers_auth_numbering_when_it_is_present():
    cols = ["group_PDB", "id", "type_symbol", "label_atom_id", "label_alt_id",
            "label_comp_id", "label_asym_id", "label_seq_id", "auth_asym_id",
            "auth_seq_id", "Cartn_x", "Cartn_y", "Cartn_z", "pdbx_PDB_model_num"]
    res = S.parse_mmcif(_cif(
        ["ATOM 1 C CA . ALA A 1 B 57 0.000 0.000 0.000 1"], cols))
    assert res[0].chain == "B"
    assert res[0].resid == "57"


def test_an_empty_cif_is_an_error_not_an_empty_list():
    with pytest.raises(S.StructureError):
        S.parse_mmcif("data_test\n#\n")


def test_read_structure_dispatches_on_extension(tmp_path):
    import gzip
    pdb = tmp_path / "a.pdb"
    pdb.write_text(_pdb([atom(1, "CA", "GLY", "A", 1, 0, 0, 0)]))
    assert S.sequence(S.read_structure(pdb)) == "G"
    cif = tmp_path / "b.cif"
    cif.write_text(_cif(["ATOM 1 C CA . TRP A 1 0.000 0.000 0.000 1"]))
    assert S.sequence(S.read_structure(cif)) == "W"
    gz = tmp_path / "c.cif.gz"
    gz.write_bytes(gzip.compress(cif.read_bytes()))
    assert S.sequence(S.read_structure(gz)) == "W"
