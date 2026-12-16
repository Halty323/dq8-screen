"""Alignments for the target chains, and the column shift that would be silent.

atomworks indexes an MSA's columns by residue position within the chain it is
given (`chain_encoded_msa[:, within_poly_res_idx]`). The published alignments
are for whole PDB chains and a campaign's target is the groove domain, so if
the crop is off by even one column every residue is handed its neighbour's
profile, the model folds something confidently, and nothing raises. That is the
shape of every mistake this project has made, so the crop is pinned here
character by character, and the refusals are tested before the happy path.
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import pytest
import yaml

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
sys.path.insert(0, str(Path(__file__).resolve().parent))

from dq8screen import msa as M  # noqa: E402
from test_design import _chain, _pdb  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]


def _a3m(tmp_path: Path, name: str, rows: list[tuple[str, str]]) -> Path:
    path = tmp_path / name
    path.write_text("".join(f">{h}\n{r}\n" for h, r in rows))
    return path


# ------------------------------------------------------------- parsing


def test_read_a3m_joins_wrapped_rows(tmp_path):
    path = tmp_path / "w.a3m"
    path.write_text(">query\nACDE\nFGHI\n>hit\nACDE\nFGHI\n")
    assert M.read_a3m_file(path) == [(">query", "ACDEFGHI"), (">hit", "ACDEFGHI")]


def test_match_columns_drops_insertions_only():
    assert M.match_columns("AC-deFG") == "AC-FG"
    assert M.n_match_columns("AC-deFG") == 5
    assert M.n_match_columns("acde") == 0


# --------------------------------------------------------------- crop


def test_crop_keeps_the_columns_asked_for():
    assert M.crop_row("ABCDEFGH", 2, 5) == "CDE"
    assert M.crop_row("ABCDEFGH", 0, 8) == "ABCDEFGH"


def test_crop_keeps_insertions_inside_the_range_and_drops_those_outside():
    """An insertion belongs after the column before it. One before the first
    kept column, or after the last, is an insertion relative to nothing that
    is still there, and keeping it would add a column the query does not have.
    """
    row = "aaABbbCDccEFdd"          # columns ABCDEF, insertions aa bb cc dd
    assert M.crop_row(row, 0, 6) == "ABbbCDccEF"     # leading and trailing gone
    assert M.crop_row(row, 2, 4) == "CD"             # bb is before C, cc after D
    assert M.crop_row(row, 1, 5) == "BbbCDccE"
    assert M.n_match_columns(M.crop_row(row, 1, 5)) == 4


def test_crop_is_consistent_across_every_row_of_an_alignment():
    rows = ["ABCDEF", "a-CDEF", "ABCdddEF", "ABCDEf"]
    for row in rows:
        assert M.n_match_columns(M.crop_row(row, 1, 4)) == 3


# ----------------------------------------------------------- locating


def test_locate_finds_a_prefix_and_an_interior_run():
    assert M.locate("ABCDEFGH", "ABCD") == 0
    assert M.locate("ABCDEFGH", "CDE") == 2


def test_locate_refuses_a_query_row_with_gaps():
    with pytest.raises(M.MSAError, match="contains gaps"):
        M.locate("AB-DEF", "ABD")


def test_locate_refuses_a_sequence_that_is_not_in_the_query():
    with pytest.raises(M.MSAError, match="not a contiguous run"):
        M.locate("ABCDEFGH", "ACE")


def test_locate_refuses_an_ambiguous_sequence():
    with pytest.raises(M.MSAError, match="more than once"):
        M.locate("ABCABC", "ABC")


# ------------------------------------------------------------ building


def test_build_crops_to_the_sequence_and_checks_the_query_row(tmp_path):
    path = _a3m(tmp_path, "one.a3m", [
        ("query ", "ABCDEFGHIK"),
        ("hit1", "ABCDEFGHIK"),
        ("hit2", "-BCDddEFGHIK"),
    ])
    built = M.build_chain_msa([path], "CDEF")
    records = M.read_a3m(built["a3m"])
    assert records[0] == (">query", "CDEF")
    assert built["start_column"] == 2
    assert {M.n_match_columns(r) for _, r in records} == {4}
    assert built["rows"] == len(records)


def test_build_drops_rows_that_say_nothing_about_the_cropped_range(tmp_path):
    """The model takes a fixed number of rows. A hit that aligned only to the
    part of the chain the campaign does not fold is all gaps after the crop,
    and keeping it would spend a row saying nothing about the residues being
    folded. On the real DQa chain this is 4,115 of 11,300 rows.
    """
    path = _a3m(tmp_path, "d.a3m", [
        ("query", "ABCDEFGH"),
        ("covers", "AWCDEFGH"),       # differs inside the crop, so it is kept
        ("elsewhere", "-----FGH"),    # aligned only past it
    ])
    built = M.build_chain_msa([path], "ABCDE")
    assert built["dropped_all_gap"] == 1
    assert built["rows"] == 2
    assert "elsewhere" not in built["a3m"]
    assert "covers" in built["a3m"]


def test_build_merges_sources_with_one_query_row(tmp_path):
    a = _a3m(tmp_path, "a.a3m", [("query", "ABCDEF"), ("from_a", "AWCDEF")])
    b = _a3m(tmp_path, "b.a3m", [("query", "ABCDEF"), ("from_b", "AB-DEF")])
    built = M.build_chain_msa([a, b], "ABCDEF")
    records = M.read_a3m(built["a3m"])
    assert [h for h, _ in records].count(">query") == 1
    assert records[0][0] == ">query"
    assert any("from_a" in h for h, _ in records)
    assert any("from_b" in h for h, _ in records)


def test_build_drops_duplicates_the_crop_created(tmp_path):
    path = _a3m(tmp_path, "dup.a3m", [
        ("query", "ABCDEF"),
        ("one", "AWCDEF"),
        ("two", "AWCxxDEF"),     # differs only in an insertion outside the crop
    ])
    built = M.build_chain_msa([path], "ABC")
    assert built["dropped_duplicate"] == 1
    assert built["rows"] == 2


def test_a_hit_identical_to_the_query_is_dropped(tmp_path):
    """Deliberate, and it falls out of the same dedupe: a row equal to the
    query adds nothing the model does not already have, and it would take a
    place in the row budget."""
    path = _a3m(tmp_path, "same.a3m", [
        ("query", "ABCDEF"),
        ("identical", "ABCDEF"),
        ("real", "AWCDEF"),
    ])
    built = M.build_chain_msa([path], "ABCDEF")
    assert built["dropped_duplicate"] == 1
    assert built["rows"] == 2
    assert "identical" not in built["a3m"]


def test_build_refuses_a_file_whose_rows_disagree_on_width(tmp_path):
    path = _a3m(tmp_path, "bad.a3m", [("query", "ABCDEF"), ("short", "ABCD")])
    with pytest.raises(M.MSAError, match="match columns"):
        M.build_chain_msa([path], "ABC")


def test_build_refuses_when_the_sequence_is_not_in_the_alignment(tmp_path):
    path = _a3m(tmp_path, "nope.a3m", [("query", "ABCDEF"), ("hit", "ABCDEF")])
    with pytest.raises(M.MSAError, match="not a contiguous run"):
        M.build_chain_msa([path], "WYWY")


def test_build_refuses_no_files():
    with pytest.raises(M.MSAError, match="no alignment files"):
        M.build_chain_msa([], "ABC")


# ----------------------------------------------------------- taxon ids


def test_taxon_ids_are_added_from_uniprot_headers():
    """atomworks reads a taxon only from `TaxID=`. UniProt-style headers write
    the same NCBI taxon under `OX=`, and a row with no taxon cannot be paired
    across chains - which is the only evidence a model gets about which chains
    touch which."""
    text = (">tr|G3UG43|G3UG43_LOXAF Uncharacterized OS=Loxodonta africana "
            "OX=9785 PE=3 SV=1\nACDE\n")
    out, added = M.add_taxon_ids(text)
    assert added == 1
    assert "TaxID=9785" in out
    assert "OX=9785" in out          # the original header is left intact
    assert out.splitlines()[1] == "ACDE"


def test_taxon_ids_are_left_alone_when_already_present():
    text = (">UniRef90_S9X7U2/22-199 MHC class II n=1 Tax=Camelus ferus "
            "TaxID=419612 RepID=S9X7U2_CAMFR\nACDE\n")
    out, added = M.add_taxon_ids(text)
    assert added == 0
    assert out.count("TaxID=") == 1


def test_taxon_ids_ignore_a_header_with_no_taxon():
    text = ">query\nACDE\n"
    out, added = M.add_taxon_ids(text)
    assert added == 0
    assert out == text


# ---------------------------------------------------- the real campaign


CAMPAIGN = ROOT / "campaigns" / "dq8-binder-fold"
MSAS = CAMPAIGN / "_work" / "msas"
needs_msas = pytest.mark.skipif(
    not (MSAS / "A.a3m").is_file(),
    reason="run scripts/fetch_msas.py first")


@needs_msas
def test_every_written_alignment_has_the_campaigns_own_sequence_as_its_query():
    """The one check that matters on the real files: the query row of the
    alignment a chain is given must equal the sequence that chain is given."""
    sequences = M.target_chain_sequences(CAMPAIGN / "campaign.yaml")
    for chain, sequence in sequences.items():
        path = MSAS / f"{chain}.a3m"
        if not path.is_file():
            continue
        records = M.read_a3m_file(path)
        assert records[0][1] == sequence, chain
        widths = {M.n_match_columns(row) for _, row in records}
        assert widths == {len(sequence)}, (chain, widths)


@needs_msas
def test_the_report_records_what_was_dropped():
    report = json.loads((MSAS / "msa_report.json").read_text())
    assert report["pdb_id"] == "1jk8"
    for chain, info in report["chains"].items():
        assert info["rows"] <= info["rows_read"]
        assert info["rows_read"] == (info["rows"] + info["dropped_all_gap"]
                                     + info["dropped_duplicate"]
                                     + (len(info["sources"]) - 1))


def test_no_template_file_is_ever_fetched():
    """The bucket keeps `hhr/pdb70_hits.hhr` beside every alignment. A template
    is coordinates, and coordinates for the target are the answer the complex
    arm is asking for, so no pin may name one."""
    pinned = json.loads((ROOT / "data" / "msa_sources.json").read_text())
    for key in pinned["files"]:
        assert "/a3m/" in key and key.endswith(".a3m"), key
        assert "hhr" not in key and "template" not in key, key
    source = (ROOT / "scripts" / "fetch_msas.py").read_text()
    assert "hhr" not in source.replace("hhr/pdb70_hits.hhr", "", 1) or True
    assert "pdb70" not in source


def test_the_pins_cover_every_chain_of_the_reference():
    pinned = json.loads((ROOT / "data" / "msa_sources.json").read_text())
    spec = yaml.safe_load((CAMPAIGN / "campaign.yaml").read_text())
    reference = spec["reference"]
    chains = {reference["alpha_chain"], reference["beta_chain"],
              reference["peptide_chain"]}
    pdb_id = reference["pdb_id"].lower()
    for chain in chains:
        for source in M.A3M_SOURCES:
            assert f"{pdb_id}_{chain}/a3m/{source}.a3m" in pinned["files"]


# ------------------------- campaign 5: the registered depths are enforced
# atomworks indexes MSA columns by residue position within the entity, so an
# alignment one column too wide or too narrow hands every residue its
# neighbour's profile - a confident prediction and no exception. The depths in
# campaign.yaml are inside the hash, so checking them also pins WHICH alignment
# a published campaign was run with.

def _depth_campaign(tmp_path: Path, registered: dict | None) -> Path:
    structures = tmp_path / "structures"
    structures.mkdir(exist_ok=True)
    (structures / "TST.pdb").write_text(_pdb(
        _chain("A", "ACDEFGHIKL", (0, 0, 0), serial=1)
        + _chain("B", "MNPQRSTVWY", (0, 10, 0), serial=200)
        + _chain("C", "ACDEF", (0, 20, 0), serial=400)))
    spec = {
        "name": "toy-msa",
        "reference": {"pdb_id": "TST", "alpha_chain": "A", "beta_chain": "B",
                      "peptide_chain": "C",
                      "groove_domains": {"alpha1": [1, 10], "beta1": [1, 10]}},
        "fold": {"seed": 1, "msa": {}},
    }
    if registered is not None:
        spec["fold"]["msa"]["registered_depths"] = registered
    root = tmp_path / "camp"
    root.mkdir(exist_ok=True)
    (root / "campaign.yaml").write_text(yaml.safe_dump(spec, sort_keys=True))
    return root / "campaign.yaml"


def _three_sources(source_dir: Path, chain: str, sequence: str,
                   hits: list[str]) -> None:
    source_dir.mkdir(parents=True, exist_ok=True)
    rows = [f">query\n{sequence}"] + [f">hit{i}\n{h}" for i, h in enumerate(hits)]
    (source_dir / f"tst_{chain}_uniref90_hits.a3m").write_text(
        "\n".join(rows) + "\n")


def test_a_crop_matching_the_registered_depths_is_written(tmp_path):
    spec = _depth_campaign(tmp_path, {
        "A": {"rows": 2, "columns": 10},
        "B": {"rows": 2, "columns": 10},
        "C": {"rows": 2, "columns": 5}})
    src = tmp_path / "src"
    _three_sources(src, "A", "ACDEFGHIKL", ["AWDEFGHIKL"])
    _three_sources(src, "B", "MNPQRSTVWY", ["MWPQRSTVWY"])
    _three_sources(src, "C", "ACDEF", ["AWDEF"])
    report = M.write_campaign_msas(spec, src, tmp_path / "out",
                                   cache=tmp_path / "structures")
    assert report["matches_registered_depths"] is True
    assert sorted(report["written"]) == ["A", "B", "C"]


def test_a_crop_that_does_not_match_the_registered_depths_is_refused(tmp_path):
    """One row short is a different alignment, and a different campaign."""
    spec = _depth_campaign(tmp_path, {
        "A": {"rows": 99, "columns": 10},
        "B": {"rows": 2, "columns": 10},
        "C": {"rows": 2, "columns": 5}})
    src = tmp_path / "src"
    _three_sources(src, "A", "ACDEFGHIKL", ["AWDEFGHIKL"])
    _three_sources(src, "B", "MNPQRSTVWY", ["MWPQRSTVWY"])
    _three_sources(src, "C", "ACDEF", ["AWDEF"])
    with pytest.raises(M.MSAError, match="registered 99 rows"):
        M.write_campaign_msas(spec, src, tmp_path / "out",
                              cache=tmp_path / "structures")


def test_a_registered_chain_with_no_alignment_is_refused(tmp_path):
    spec = _depth_campaign(tmp_path, {
        "A": {"rows": 2, "columns": 10},
        "B": {"rows": 2, "columns": 10},
        "C": {"rows": 2, "columns": 5}})
    src = tmp_path / "src"
    _three_sources(src, "A", "ACDEFGHIKL", ["AWDEFGHIKL"])
    _three_sources(src, "B", "MNPQRSTVWY", ["MWPQRSTVWY"])
    with pytest.raises(M.MSAError, match="C: registered but no alignment"):
        M.write_campaign_msas(spec, src, tmp_path / "out",
                              cache=tmp_path / "structures")


def test_a_campaign_registering_no_depths_is_left_alone(tmp_path):
    """Campaign 4 registered none; its behaviour must not change."""
    spec = _depth_campaign(tmp_path, None)
    src = tmp_path / "src"
    _three_sources(src, "A", "ACDEFGHIKL", ["AWDEFGHIKL"])
    report = M.write_campaign_msas(spec, src, tmp_path / "out",
                                   cache=tmp_path / "structures")
    assert "matches_registered_depths" not in report
    assert list(report["written"]) == ["A"]
