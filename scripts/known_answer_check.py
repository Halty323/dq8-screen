#!/usr/bin/env python3
"""Spiked unit: score a real T cell receptor as if it were a design.

The architecture for this project calls for work units with known answers
mixed in among the real ones, so a client that silently computes the wrong
thing is caught rather than trusted. This is that check for Track B's scoring
path, and it runs on the rented GPU box before any real design is scored.

What it does: takes the T1D3 receptor from 6DFX, superposes it onto 1JK8 the
way the footprint campaign did, then writes it out in the shape RFdiffusion3
emits - binder as chain A, target relabelled B/C/D and renumbered from 1 - and
pushes it through exactly the scoring the designs will get. The answer is
already published in campaigns/dq8-cover-objective/published/objective.json,
so any disagreement means the scoring path on this machine is wrong.

It is not a formality. Writing it caught two real bugs in the chain mapping,
both of which produced confident wrong numbers rather than errors:

  1. Chains were assigned in file order, so a long designed chain could claim
     a reference chain by coincidence and displace the real one.
  2. The identity threshold was applied only to the reference chain, and a
     431-residue receptor chain matches all 14 residues of the insulin peptide
     by chance - a perfect 1.00 - which tied with the real peptide.

Usage:  python3 scripts/known_answer_check.py [campaign_dir]
Exit 0 if the scoring reproduces the published value, 1 otherwise.
"""

from __future__ import annotations

import gzip
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

import yaml  # noqa: E402

from dq8screen import design as D  # noqa: E402
from dq8screen import footprint as F  # noqa: E402
from dq8screen import structure as S  # noqa: E402

FOOTPRINT_CAMPAIGN = ROOT / "campaigns" / "dq8-tcr-footprint"
OBJECTIVE_JSON = (ROOT / "campaigns" / "dq8-cover-objective" / "published"
                  / "objective.json")
CONTROL_INTERFACE = "6DFX-copy1"
TOLERANCE_A2 = 1.0
TOLERANCE_SPEC = 0.002


def write_as_design_output(tcr, kept, path: Path) -> None:
    """Emit the receptor the way RFdiffusion3 emits a design.

    Gzipped mmCIF with label_* columns only, binder first as chain A, target
    relabelled B/C/D and renumbered from 1. Every one of those is a chance for
    the scoring to quietly read the wrong thing, which is the point of putting
    the control through them.
    """
    cols = ["group_PDB", "id", "type_symbol", "label_atom_id", "label_alt_id",
            "label_comp_id", "label_asym_id", "label_seq_id",
            "Cartn_x", "Cartn_y", "Cartn_z", "pdbx_PDB_model_num"]
    rows: list[str] = []
    serial = 1

    def emit(residues, chain: str) -> None:
        nonlocal serial
        for i, r in enumerate(residues, start=1):
            for name, el, xyz in zip(r.atom_names, r.elements, r.coords):
                quoted = f'"{name}"' if "'" in name else name
                rows.append(
                    f"ATOM {serial} {el} {quoted} . {r.name} {chain} {i} "
                    f"{xyz[0]:.3f} {xyz[1]:.3f} {xyz[2]:.3f} 1")
                serial += 1

    emit(tcr, "A")
    for chain, residues in zip("BCD", kept):
        emit(residues, chain)
    header = "\n".join(f"_atom_site.{c}" for c in cols)
    text = f"data_known_answer\n#\nloop_\n{header}\n" + "\n".join(rows) + "\n#\n"
    path.write_bytes(gzip.compress(text.encode()))


def main(argv: list[str]) -> int:
    campaign = Path(argv[1]) if len(argv) > 1 else ROOT / "campaigns" / "dq8-binder-pilot"
    spec = yaml.safe_load((campaign / "campaign.yaml").read_text())
    fspec = yaml.safe_load((FOOTPRINT_CAMPAIGN / "campaign.yaml").read_text())
    groove = {k: tuple(v) for k, v in fspec["reference"]["groove_domains"].items()}
    cache = FOOTPRINT_CAMPAIGN / "_work" / "structures"

    ref_by = S.by_chain(S.parse_pdb(F.fetch("1JK8", cache).read_text()))
    iface = next(i for i in fspec["interfaces"] if i["id"] == CONTROL_INTERFACE)
    placed = F.superpose_onto_reference(
        iface, F.fetch(iface["pdb_id"], cache),
        {"alpha1": ref_by["A"], "beta1": ref_by["B"]}, groove)

    kept = list(D._groove_residues(ref_by, spec).values())
    out_dir = campaign / "_work" / "known_answer"
    out_dir.mkdir(parents=True, exist_ok=True)
    write_as_design_output(placed["tcr_residues"], kept,
                           out_dir / "known_answer_tcr.cif.gz")

    # publish=False: this is a control, and with publishing on it
    # overwrote the campaign's own published/designs.json with its one row.
    report = D.score_designs(campaign / "campaign.yaml", out_dir,
                             publish=False)
    if report["designs_rejected"]:
        print("FAIL: the control was refused by the frame check:")
        for e in report["rejections"]:
            print("   ", e["error"])
        return 1
    got = report["designs"][0]

    expected = next(o for o in json.loads(OBJECTIVE_JSON.read_text())["observed"]
                    if o["id"] == CONTROL_INTERFACE)
    d_cov = abs(got["coverage_A2"] - expected["coverage_A2"])
    d_spec = abs(got["specificity"] - expected["specificity"])

    print(f"control:     {CONTROL_INTERFACE} ({iface['tcr']}) scored as a design")
    print(f"coverage:    {got['coverage_A2']:.1f} A^2   "
          f"published {expected['coverage_A2']:.1f}   diff {d_cov:.2f}")
    print(f"specificity: {got['specificity']:.4f}       "
          f"published {expected['specificity']:.4f}   diff {d_spec:.4f}")
    print(f"frame RMSD:  {got['frame_rmsd_A']} A")

    ok = d_cov <= TOLERANCE_A2 and d_spec <= TOLERANCE_SPEC
    if not ok:
        print("\nFAIL: this machine does not reproduce the published score. "
              "Do not trust any design score from this run.")
        return 1
    print("\nPASS: the scoring path reproduces the published value.")
    # Not a pass on the campaign's own criteria, and that is expected.
    print(f"note: this control has {got['clashes_full_structure']} clashes against "
          "the full structure and so would NOT pass the pilot's zero-clash\n"
          "      criterion. That is correct. The receptor was crystallised on a "
          "different insulin peptide,\n      so its side chains overlap 1JK8's "
          "by a little. A design has no such excuse: it is generated\n      "
          "against this exact target, so zero clashes is the right bar for one.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main(sys.argv))
