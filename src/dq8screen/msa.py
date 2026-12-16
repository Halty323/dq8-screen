"""Multiple sequence alignments for the target chains of a fold campaign.

WHY THIS EXISTS. Campaign 4's target control failed: RoseTTAFold3 folded DQ8
from sequence alone to 18.5 A from its crystal structure, so the complex arm
was refused as uninterpretable and the independent fold of a binder *on its
target* could not be done. A de novo binder has no homologs and must stay
single-sequence, but DQ8 is a natural protein with thousands, and the fold
failed for want of them.

WHERE THE ALIGNMENTS COME FROM. OpenProteinSet (Ahdritz et al. 2023) published
the MSAs OpenFold was trained on, including one per PDB chain, computed with
jackhmmer/hhblits against UniRef90, BFD/UniClust30 and MGnify. It covers
1JK8 - this project's reference structure - chain for chain. So no MSA search
has to run here: the alignments for exactly these chains already exist, and the
bucket is on a host this environment can reach. `scripts/fetch_msas.py`
downloads them against pinned sizes and hashes.

WHAT IS DELIBERATELY NOT TAKEN. Each OpenProteinSet chain also carries
`hhr/pdb70_hits.hhr`, which is a list of structural template hits. Templates
are coordinates, and coordinates handed to the model are the answer to the
question the complex arm asks. Only the `a3m/` sequence alignments are used.

THE TRAP THIS MODULE EXISTS TO CLOSE. atomworks indexes an MSA's columns by
residue index within the polymer entity, taken from the sequence handed to the
model (`chain_encoded_msa[:, within_poly_res_idx]`). A campaign's target chains
are the groove domains - DQa 1-84, DQb 1-95 - and the published alignments are
for the whole chains. The groove domains happen to be prefixes, so passing the
alignments through unchanged would work by coincidence; and if they ever stop
being prefixes the columns shift by however much the offset is, every residue
is given another residue's profile, and nothing raises. So the chain's sequence
is located in the query row, the alignment is cropped to exactly that range,
and the result is checked to have a query row equal to the sequence the model
will be given.
"""

from __future__ import annotations

import gzip
import json
from pathlib import Path

import yaml

from . import footprint as F
from . import structure as S
from .design import _groove_residues

# In the order they are concatenated. UniRef90 is the deepest and carries
# NCBI taxon ids, so it goes first and supplies the query row.
A3M_SOURCES = ("uniref90_hits", "bfd_uniclust_hits", "mgnify_hits")

GAP = "-"


class MSAError(Exception):
    pass


# ----------------------------------------------------------------- a3m

def read_a3m(text: str) -> list[tuple[str, str]]:
    """Records of an a3m, as (header, row). Headers keep their '>'.

    In an a3m an uppercase letter or a gap is a MATCH COLUMN and a lowercase
    letter is an insertion relative to the query, which is not a column. Every
    row therefore has the same number of match columns and a different length.
    """
    records: list[tuple[str, str]] = []
    header: str | None = None
    parts: list[str] = []
    for line in text.splitlines():
        if line.startswith(">"):
            if header is not None:
                records.append((header, "".join(parts)))
            header, parts = line, []
        elif line.strip():
            parts.append(line.strip())
    if header is not None:
        records.append((header, "".join(parts)))
    return records


def read_a3m_file(path: str | Path) -> list[tuple[str, str]]:
    path = Path(path)
    raw = (gzip.decompress(path.read_bytes()) if path.suffix == ".gz"
           else path.read_bytes())
    return read_a3m(raw.decode())


def match_columns(row: str) -> str:
    """The row reduced to its match columns: uppercase letters and gaps."""
    return "".join(c for c in row if not c.islower())


def n_match_columns(row: str) -> int:
    return sum(1 for c in row if not c.islower())


def crop_row(row: str, start: int, stop: int) -> str:
    """One row, cropped to match columns [start, stop).

    An insertion belongs after the match column before it, so insertions are
    kept only when they fall strictly inside the kept range: one before the
    first kept column, or after the last, has nothing to be an insertion
    relative to any more.
    """
    out: list[str] = []
    col = 0
    for c in row:
        if c.islower():
            if start < col < stop:
                out.append(c)
        else:
            if start <= col < stop:
                out.append(c)
            col += 1
    return "".join(out)


def locate(query_row: str, sequence: str) -> int:
    """The match-column index where `sequence` starts in the query row.

    Refuses rather than guesses. A query row with gaps in it is not a query
    row; a sequence that is not a contiguous run of the query's columns cannot
    be given this alignment at all, because the model will index the columns by
    position and will not notice.
    """
    columns = match_columns(query_row)
    if GAP in columns:
        raise MSAError(
            "the query row of this alignment contains gaps, so it is not the "
            "query sequence. Check that the first record of the a3m is the "
            "query and not a hit.")
    at = columns.find(sequence)
    if at < 0:
        raise MSAError(
            f"the target chain's {len(sequence)}-residue sequence is not a "
            f"contiguous run of this alignment's {len(columns)} query "
            "columns, so there is no column range that corresponds to it. "
            f"chain starts {sequence[:25]!r}; query starts {columns[:25]!r}")
    if columns.find(sequence, at + 1) >= 0:
        raise MSAError(
            "the target chain's sequence occurs more than once in the query "
            "row; which copy the model would be given is ambiguous.")
    return at


def build_chain_msa(paths: list[str | Path], sequence: str) -> dict:
    """Merge the alignments for one chain and crop them to `sequence`.

    Returns the a3m text and what was dropped getting there.
    """
    if not paths:
        raise MSAError("no alignment files given for this chain")
    start = None
    kept: list[tuple[str, str]] = []
    seen: set[str] = set()
    rows_in = all_gap = duplicate = 0
    for path in paths:
        records = read_a3m_file(path)
        if not records:
            raise MSAError(f"{Path(path).name} holds no records")
        query_row = records[0][1]
        at = locate(query_row, sequence)
        if start is None:
            start = at
        width = n_match_columns(query_row)
        if at + len(sequence) > width:
            raise MSAError(
                f"{Path(path).name}: the chain's sequence runs past the end of "
                f"the alignment ({at} + {len(sequence)} > {width})")
        for i, (header, row) in enumerate(records):
            if n_match_columns(row) != width:
                raise MSAError(
                    f"{Path(path).name} row {i} has {n_match_columns(row)} "
                    f"match columns and the query has {width}; this file is "
                    "not a valid a3m and its columns would not line up")
            rows_in += 1
            if i == 0 and kept:
                continue            # one query row, from the first source
            cropped = crop_row(row, at, at + len(sequence))
            if i > 0 and set(match_columns(cropped)) <= {GAP}:
                # Nothing left over the groove domain. These are hits that
                # aligned only to the part of the chain this campaign does not
                # use, and keeping them would spend the model's row budget on
                # rows that say nothing about the residues being folded.
                all_gap += 1
                continue
            if cropped in seen:
                duplicate += 1
                continue
            seen.add(cropped)
            kept.append((header if i else ">query", cropped))
    if not kept:
        raise MSAError("every row was dropped; no alignment left to write")
    if kept[0][1] != sequence:
        raise MSAError(
            "the cropped query row does not equal the sequence the model will "
            f"be given.\n  cropped: {kept[0][1]}\n  expected: {sequence}")
    text = "".join(f"{h}\n{r}\n" for h, r in kept)
    return {"a3m": text, "rows": len(kept), "rows_read": rows_in,
            "dropped_all_gap": all_gap, "dropped_duplicate": duplicate,
            "start_column": start, "columns": len(sequence)}


def add_taxon_ids(text: str) -> tuple[str, int]:
    """Rewrite UniProt `OX=<n>` headers to also carry `TaxID=<n>`.

    atomworks reads a taxon id only from `TaxID=`, which UniRef90 headers have
    and UniProt-style BFD/UniClust headers do not - they write the same NCBI
    taxon under `OX=`. Rows without a taxon id cannot be paired across chains,
    and pairing by species is how a model is given any evidence about which
    chains touch which. The original header is left intact and the tag added.
    """
    out, added = [], 0
    for line in text.splitlines():
        if line.startswith(">") and "TaxID=" not in line and " OX=" in line:
            tail = line.split(" OX=", 1)[1]
            digits = ""
            for ch in tail:
                if ch.isdigit():
                    digits += ch
                else:
                    break
            if digits:
                line = f"{line} TaxID={digits}"
                added += 1
        out.append(line)
    return "\n".join(out) + "\n", added


# ------------------------------------------------------- campaign wiring

def target_chain_sequences(spec_path: str | Path, *,
                           cache: str | Path | None = None) -> dict[str, str]:
    """The target chains a fold campaign gives the model, in input order.

    Keyed by the reference's own chain letters, which is how the published
    alignments are named; `fold_inputs` relabels them B/C/D for RF3 and the
    scorer finds them by sequence afterwards.
    """
    spec_path = Path(spec_path)
    spec = yaml.safe_load(spec_path.read_text())
    cache_dir = Path(cache) if cache else spec_path.parent / "_work" / "structures"
    ref_by = S.by_chain(S.parse_pdb(
        F.fetch(spec["reference"]["pdb_id"], cache_dir).read_text()))
    return {chain: S.sequence(residues)
            for chain, residues in _groove_residues(ref_by, spec).items()}


def write_campaign_msas(spec_path: str | Path, source_dir: str | Path,
                        out_dir: str | Path, *,
                        cache: str | Path | None = None,
                        sources: tuple[str, ...] = A3M_SOURCES,
                        min_rows: int = 2) -> dict:
    """Crop the downloaded alignments to a campaign's target chains.

    `source_dir` holds `<pdb_id>_<chain>_<source>.a3m` as fetch_msas.py writes
    them. One file per chain is written to `out_dir`, named by the reference's
    chain letter, with a query row equal to the sequence that chain will have
    in the fold input. A chain whose alignment is too shallow to be worth
    anything is reported and left out rather than written as a near-empty file
    that would read as an alignment.

    REGISTERED DEPTHS. If the campaign registers `fold.msa.registered_depths`
    - a row and column count per chain - the crop is checked against it and a
    mismatch is an error. That check exists because atomworks indexes MSA
    columns by residue position within the entity: an alignment one column too
    wide or too narrow hands every residue its neighbour's profile, with a
    confident prediction and no exception, which is the failure this project
    keeps finding. A registered depth also pins WHICH alignment a campaign was
    run with, so re-downloading a deeper UniRef later cannot quietly change the
    inputs of a campaign that has already been published.
    """
    spec = yaml.safe_load(Path(spec_path).read_text())
    pdb_id = spec["reference"]["pdb_id"].lower()
    sequences = target_chain_sequences(spec_path, cache=cache)
    source_dir, out_dir = Path(source_dir), Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    report: dict = {"pdb_id": pdb_id, "chains": {}, "written": {}, "skipped": {}}
    for chain, sequence in sequences.items():
        paths = [source_dir / f"{pdb_id}_{chain}_{src}.a3m" for src in sources]
        present = [p for p in paths if p.is_file()]
        if not present:
            report["skipped"][chain] = "no alignment files downloaded"
            continue
        built = build_chain_msa(present, sequence)
        text, tagged = add_taxon_ids(built["a3m"])
        built["taxon_ids_added"] = tagged
        built["sources"] = [p.name for p in present]
        report["chains"][chain] = {k: v for k, v in built.items() if k != "a3m"}
        if built["rows"] < min_rows:
            # One row is the query, which is what the model already has.
            report["skipped"][chain] = (
                f"only {built['rows']} row(s) after cropping; this chain gets "
                "no alignment and is folded single-sequence")
            continue
        path = out_dir / f"{chain}.a3m"
        path.write_text(text)
        report["written"][chain] = str(path)
    registered = ((spec.get("fold") or {}).get("msa") or {}).get(
        "registered_depths")
    if registered:
        report["registered_depths"] = registered
        wrong = []
        for chain, want in registered.items():
            got = report["chains"].get(chain)
            if got is None:
                wrong.append(f"{chain}: registered but no alignment was built")
                continue
            if int(got["rows"]) != int(want["rows"]) or \
                    int(got["columns"]) != int(want["columns"]):
                wrong.append(
                    f"{chain}: registered {want['rows']} rows over "
                    f"{want['columns']} columns, built {got['rows']} rows over "
                    f"{got['columns']} columns")
        extra = [c for c in report["chains"] if c not in registered]
        if extra:
            wrong.append(f"alignments built for unregistered chain(s) {extra}")
        report["matches_registered_depths"] = not wrong
        if wrong:
            raise MSAError(
                "the cropped alignments do not match the depths registered in "
                + str(Path(spec_path)) + ":\n  " + "\n  ".join(wrong)
                + "\nA different alignment is a different campaign. Either the "
                "source files changed, or the crop is wrong - and a crop that "
                "is wrong by one column gives every residue its neighbour's "
                "profile with no error raised.")
    (out_dir / "msa_report.json").write_text(json.dumps(report, indent=2))
    return report
