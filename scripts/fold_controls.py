#!/usr/bin/env python3
"""The controls that need their own input, not a design's.

  target-input CAMPAIGN OUT.json [--msa-dir DIR]
      Write an RF3 input holding the target alone - DQalpha, DQbeta and the
      insulin peptide, no binder - so it can be folded and compared with the
      crystal structure. With --msa-dir, TWO examples are written: one with an
      alignment on every target chain and one with none, identical in every
      other respect, seed included. The second is not a spare; it is the
      MSA-delivery control described below.

  target-check CAMPAIGN FOLD_DIR
      Compare those predictions with 1JK8 over the groove domains, say whether
      the complex arm is interpretable at all, and - when both were folded -
      report the MSA-delivery control and the campaign's H3.

WHY THE SECOND ONE DECIDES WHETHER AN ARM MEANS ANYTHING

The complex arm folds a binder together with the MHC and reads an interface
confidence off the result. Every chain in it is folded single-sequence,
because a de novo binder has no alignment to give and this environment has no
MSA route. If RF3 cannot place the MHC and the peptide correctly from sequence
alone, then an interface predicted against it is a confident number about a
structure that does not exist, and the honest report is that the arm is
uninterpretable - not a table of ipTM values with a caveat underneath.

This is not a blind test of RF3. 1JK8 is in the PDB and almost certainly in
its training data, so a good result here is partly memory. That is fine: the
complex arm needs the target geometry to be right, not to be predicted
impressively. A bad result would be the informative one.

Exit code is 0 either way. A control that reports "uninterpretable" has done
its job; failing the run would delete the finding.
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import yaml

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "src"))

from dq8screen import fold as FO  # noqa: E402
from dq8screen import footprint as F  # noqa: E402
from dq8screen import structure as S  # noqa: E402
from dq8screen.design import _groove_residues  # noqa: E402

EXAMPLE_ID = "target_only__control"       # campaign 4: single-sequence
EXAMPLE_MSA = "target_only__msa"          # campaign 5: with alignments
EXAMPLE_NOMSA = "target_only__nomsa"      # campaign 5: the delivery control
DEFAULT_MAX_RMSD_A = 3.0

# The MSA-delivery control's own limits. Two predictions of the same chains,
# same seed, differing only in whether an alignment was attached, must DIFFER.
# If they are identical the msa_path was silently ignored - a chain whose
# alignment is not found is folded single-sequence with no error raised - and
# the campaign's central change never reached the model, which would otherwise
# be written up as "alignments did not help".
MIN_DELIVERY_RMSD_A = 1.0
MIN_DELIVERY_PLDDT_DIFF = 0.02


def _target(campaign: Path):
    spec = yaml.safe_load((campaign / "campaign.yaml").read_text())
    cache = campaign / "_work" / "structures"
    ref_path = F.fetch(spec["reference"]["pdb_id"], cache)
    ref_by = S.by_chain(S.parse_pdb(ref_path.read_text()))
    return spec, _groove_residues(ref_by, spec)


def _max_rmsd(spec: dict) -> float:
    """The gate, from the campaign file if it registers one.

    Campaign 4 wrote 3.0 into its control prose and this script carried it as a
    constant. Campaign 5 registers it as `pass_criteria.max_target_frame_rmsd_A`
    so that nothing has to agree with a constant by hand.
    """
    return float((spec.get("pass_criteria") or {}).get(
        "max_target_frame_rmsd_A", DEFAULT_MAX_RMSD_A))


def _components(kept, alignments: dict[str, str] | None) -> list[dict]:
    out = []
    for letter, (ref_chain, residues) in zip("ABC", kept.items()):
        component = {"seq": S.sequence(residues), "chain_id": letter,
                     "chain_type": FO.POLYPEPTIDE_L}
        if alignments and ref_chain in alignments:
            component["msa_path"] = alignments[ref_chain]
        out.append(component)
    return out


def target_input(campaign: Path, out_path: Path,
                 msa_dir: Path | None = None) -> int:
    _, kept = _target(campaign)
    entries = []
    alignments: dict[str, str] = {}
    if msa_dir is None:
        entries.append({"name": EXAMPLE_ID,
                        "components": _components(kept, None)})
    else:
        for ref_chain in kept:
            candidate = msa_dir / f"{ref_chain}.a3m"
            if candidate.is_file():
                alignments[ref_chain] = str(candidate.resolve())
        missing = [c for c in kept if c not in alignments]
        if missing:
            print(f"error: no alignment for target chain(s) {missing} in "
                  f"{msa_dir}. Run scripts/fetch_msas.py first: folding the "
                  f"target without them is what campaign 4 already did.",
                  file=sys.stderr)
            return 2
        entries.append({"name": EXAMPLE_MSA,
                        "components": _components(kept, alignments)})
        entries.append({"name": EXAMPLE_NOMSA,
                        "components": _components(kept, None)})

    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(entries, indent=2))
    total = sum(len(c["seq"]) for c in entries[0]["components"])
    print(f"wrote {out_path}")
    print(f"  {len(entries[0]['components'])} chains, {total} residues, "
          f"sequences only, no coordinates")
    for entry in entries:
        with_msa = sum(1 for c in entry["components"] if "msa_path" in c)
        print(f"  {entry['name']}: {with_msa} of "
              f"{len(entry['components'])} chains carry an alignment")
    if alignments:
        for chain, path in sorted(alignments.items()):
            rows = sum(1 for line in Path(path).read_text().splitlines()
                       if line.startswith(">"))
            print(f"    {chain}: {rows} rows, {path}")
    return 0


def _one_target(fold_dir: Path, example_id: str, reference, label: str):
    """Score one target prediction, or say why it could not be scored."""
    found = FO.find_prediction(fold_dir, example_id)
    if not found["found"]:
        return None, f"{label}: DID NOT RUN - {found['reason']}"
    predicted = S.read_structure(found["model"])
    try:
        result = FO.groove_rmsd(predicted, reference)
    except FO.FoldError as exc:
        return None, f"{label}: COULD NOT BE SCORED - {exc}"
    conf = FO.read_confidences(found["confidences"]) if found["confidences"] else {}
    return {"example_id": example_id, "label": label,
            "rmsd_A": result["rmsd_A"],
            "aligned_residues": result["aligned_residues"],
            "structure": predicted,
            "plddt": conf.get("overall_plddt"),
            "ptm": conf.get("ptm"), "iptm": conf.get("iptm")}, None


def target_check(campaign: Path, fold_dir: Path) -> int:
    spec, kept = _target(campaign)
    reference = [r for rs in kept.values() for r in rs]
    gate = _max_rmsd(spec)

    scored, notes = [], []
    for example_id, label in ((EXAMPLE_MSA, "with alignments"),
                              (EXAMPLE_NOMSA, "alignments withheld"),
                              (EXAMPLE_ID, "single-sequence")):
        got, note = _one_target(fold_dir, example_id, reference, label)
        if got is not None:
            scored.append(got)
        elif "DID NOT RUN" not in (note or ""):
            notes.append(note)
        elif example_id != EXAMPLE_ID or not scored:
            notes.append(note)

    for note in notes:
        print(note)
    if not scored:
        print("The complex arm is UNINTERPRETABLE: nothing checked the target.")
        return 0

    for got in scored:
        print(f"target ({got['label']}) vs 1JK8: CA RMSD {got['rmsd_A']:.3f} A "
              f"over {got['aligned_residues']} residues")
        if got["plddt"] is not None:
            print(f"  overall pLDDT {got['plddt']} (0-1 scale), "
                  f"pTM {got['ptm']}, ipTM {got['iptm']}")

    # The gate is decided on the arrangement the complex arm actually uses:
    # alignments on the target chains when the campaign registers them.
    primary = scored[0]
    rmsd = primary["rmsd_A"]
    if rmsd <= gate:
        print(f"PASS: {primary['label']}, at or under the registered {gate} A. "
              f"The complex arm is interpretable.")
    else:
        print(f"OVER THE REGISTERED {gate} A ({primary['label']}). The complex "
              f"arm is UNINTERPRETABLE and its criteria are not applied: an "
              f"interface predicted against a target in the wrong shape says "
              f"nothing.")

    _h3(spec, primary, gate)
    _delivery(scored)
    return 0


def _h3(spec: dict, primary: dict, gate: float) -> None:
    """The campaign's H3, if it registered one, against its pinned number."""
    h3 = (spec.get("hypotheses") or {}).get(
        "H3_alignments_make_the_target_interpretable")
    if not h3 or primary["label"] != "with alignments":
        return
    before = float(h3["comparison_single_sequence_rmsd_A"])
    print("")
    print(f"H3: predicted the alignments bring the target inside {gate} A, "
          f"from {before} A single-sequence")
    print(f"  measured {primary['rmsd_A']:.3f} A with alignments "
          f"({before - primary['rmsd_A']:+.3f} A against the pinned value)")
    print(f"  H3 {'SUPPORTED' if primary['rmsd_A'] <= gate else 'NOT SUPPORTED'}"
          f" at the registered threshold")
    if primary["rmsd_A"] > gate:
        print("  This is a result about the predictor, not about any design, "
              "and it is not a reason to loosen the gate.")


def _delivery(scored: list[dict]) -> None:
    """The MSA-delivery control: the two predictions must differ."""
    by_label = {g["label"]: g for g in scored}
    a, b = by_label.get("with alignments"), by_label.get("alignments withheld")
    print("")
    if a is None or b is None:
        print("MSA DELIVERY CONTROL: NOT RUN - it needs both target folds, "
              "with and without alignments. Without it, an unchanged result "
              "cannot be told from an ignored msa_path.")
        return
    try:
        between = FO.groove_rmsd(a["structure"], b["structure"])["rmsd_A"]
    except FO.FoldError as exc:
        print(f"MSA DELIVERY CONTROL: COULD NOT BE SCORED - {exc}")
        return
    plddt_diff = (abs(a["plddt"] - b["plddt"])
                  if a["plddt"] is not None and b["plddt"] is not None else 0.0)
    delivered = (between > MIN_DELIVERY_RMSD_A
                 or plddt_diff > MIN_DELIVERY_PLDDT_DIFF)
    print(f"MSA DELIVERY CONTROL: the two target folds differ by "
          f"{between:.3f} A and {plddt_diff:.4f} pLDDT")
    if delivered:
        print(f"  DELIVERED: over the registered {MIN_DELIVERY_RMSD_A} A or "
              f"{MIN_DELIVERY_PLDDT_DIFF} pLDDT. The alignments reached the "
              f"model.")
    else:
        print(f"  NOT DELIVERED. The two predictions are the same to within "
              f"{MIN_DELIVERY_RMSD_A} A and {MIN_DELIVERY_PLDDT_DIFF} pLDDT, "
              f"so the msa_path was almost certainly ignored. Do NOT report "
              f"this run as 'alignments did not help': the campaign's central "
              f"change did not reach the model and the complex arm must be "
              f"treated as UNINTERPRETABLE.")


def main(argv: list[str]) -> int:
    if len(argv) < 4:
        print(__doc__)
        return 2
    command, campaign = argv[1], Path(argv[2])
    if not (campaign / "campaign.yaml").is_file():
        print(f"error: {campaign}/campaign.yaml not found", file=sys.stderr)
        return 2
    if command == "target-input":
        msa_dir = None
        if "--msa-dir" in argv:
            index = argv.index("--msa-dir")
            if index + 1 >= len(argv):
                print("error: --msa-dir needs a directory", file=sys.stderr)
                return 2
            msa_dir = Path(argv[index + 1])
        return target_input(campaign, Path(argv[3]), msa_dir)
    if command == "target-check":
        return target_check(campaign, Path(argv[3]))
    print(f"error: unknown command {command!r}", file=sys.stderr)
    print(__doc__)
    return 2


if __name__ == "__main__":
    sys.exit(main(sys.argv))
