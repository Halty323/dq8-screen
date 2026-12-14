#!/usr/bin/env python3
"""The two controls of campaign 4 that need their own input, not a design's.

  target-input CAMPAIGN OUT.json
      Write an RF3 input holding the target alone - DQalpha, DQbeta and the
      insulin peptide, no binder - so it can be folded single-sequence and
      compared with the crystal structure.

  target-check CAMPAIGN FOLD_DIR
      Compare that prediction with 1JK8 over the groove domains and say
      whether the complex arm is interpretable at all.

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

EXAMPLE_ID = "target_only__control"
MAX_RMSD_A = 3.0


def _target(campaign: Path):
    spec = yaml.safe_load((campaign / "campaign.yaml").read_text())
    cache = campaign / "_work" / "structures"
    ref_path = F.fetch(spec["reference"]["pdb_id"], cache)
    ref_by = S.by_chain(S.parse_pdb(ref_path.read_text()))
    return spec, _groove_residues(ref_by, spec)


def target_input(campaign: Path, out_path: Path) -> int:
    _, kept = _target(campaign)
    components = [
        {"seq": S.sequence(residues), "chain_id": letter,
         "chain_type": FO.POLYPEPTIDE_L}
        for letter, (_, residues) in zip("ABC", kept.items())
    ]
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps([{"name": EXAMPLE_ID,
                                     "components": components}], indent=2))
    total = sum(len(c["seq"]) for c in components)
    print(f"wrote {out_path}")
    print(f"  {len(components)} chains, {total} residues, sequences only")
    return 0


def target_check(campaign: Path, fold_dir: Path) -> int:
    _, kept = _target(campaign)
    reference = [r for rs in kept.values() for r in rs]

    found = FO.find_prediction(fold_dir, EXAMPLE_ID)
    if not found["found"]:
        print(f"CONTROL DID NOT RUN: {found['reason']}")
        print("The complex arm is UNINTERPRETABLE: nothing checked the target.")
        return 0

    predicted = S.read_structure(found["model"])
    try:
        result = FO.groove_rmsd(predicted, reference)
    except FO.FoldError as exc:
        print(f"CONTROL FAILED: {exc}")
        print("The complex arm is UNINTERPRETABLE.")
        return 0

    rmsd = result["rmsd_A"]
    print(f"target folded single-sequence vs 1JK8: "
          f"CA RMSD {rmsd:.3f} A over {result['aligned_residues']} residues")
    if found["confidences"]:
        conf = FO.read_confidences(found["confidences"])
        print(f"  overall pLDDT {conf.get('overall_plddt')} (0-1 scale), "
              f"pTM {conf.get('ptm')}, ipTM {conf.get('iptm')}")
    if rmsd <= MAX_RMSD_A:
        print(f"PASS: at or under the registered {MAX_RMSD_A} A. The complex "
              f"arm is interpretable.")
    else:
        print(f"OVER THE REGISTERED {MAX_RMSD_A} A. The complex arm is "
              f"UNINTERPRETABLE and its criteria are not applied: an interface "
              f"predicted against a target in the wrong shape says nothing.")
    return 0


def main(argv: list[str]) -> int:
    if len(argv) < 4:
        print(__doc__)
        return 2
    command, campaign = argv[1], Path(argv[2])
    if not (campaign / "campaign.yaml").is_file():
        print(f"error: {campaign}/campaign.yaml not found", file=sys.stderr)
        return 2
    if command == "target-input":
        return target_input(campaign, Path(argv[3]))
    if command == "target-check":
        return target_check(campaign, Path(argv[3]))
    print(f"error: unknown command {command!r}", file=sys.stderr)
    print(__doc__)
    return 2


if __name__ == "__main__":
    sys.exit(main(sys.argv))
