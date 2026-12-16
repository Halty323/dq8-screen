#!/usr/bin/env python3
"""Campaign 5's random-pose null on the CONJUNCTION of coverage and specificity.

  null-conjunction CAMPAIGN [--poses N] [--out FILE]

WHAT THIS CLOSES

dq8-cover-objective measured both halves of the objective against a thousand
random rigid placements of the real T1D3 receptor. Coverage separated
perfectly - no random pose reached the weakest real receptor and the median
random pose buried 5% of what one does - and specificity did not separate at
all, because it is a ratio: a grazing pose buries four square angstroms and
all four of them may be on the footprint, so the null's 95th percentile
specificity is 1.000. The conclusion recorded then was that specificity is
meaningless on its own and informative only above a coverage floor.

What was then OBSERVED, and never pre-registered, is that zero of the thousand
clear BOTH at once. Every campaign since has used the conjunction as its pass
criterion while that number remained an observation made after the fact.
Campaign 5 registers it:

    more than five of a thousand poses clearing both coverage >= the registered
    floor AND specificity >= the registered floor means the conjunction is
    reachable by chance and the pass criteria are not a screen.

HOW THE POSES ARE GENERATED

By dq8-cover-objective's own registered procedure and its own seed, read out
of that campaign's file rather than restated here, so these are the same
thousand poses it drew and not a new sample that happens to resemble them. The
only new thing is the verdict applied to them. The thresholds come from the
campaign being checked.

This runs on CPU and costs no GPU minutes. About a second a pose.
"""

from __future__ import annotations

import json
import sys
import time
from pathlib import Path

import numpy as np
import yaml

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "src"))

from dq8screen import footprint as F  # noqa: E402
from dq8screen import structure as S  # noqa: E402

OBJECTIVE_DIR = Path("campaigns/dq8-cover-objective")
REGISTERED_LIMIT = 5


def run(campaign: Path, poses: int | None, out_path: Path | None) -> int:
    spec = yaml.safe_load((campaign / "campaign.yaml").read_text())
    crit = spec["pass_criteria"]
    min_coverage = float(crit["min_coverage_A2"])
    min_specificity = float(crit["min_specificity"])

    pinned = spec["inherits"]["objective_campaign_id"]
    obj_dir = Path(spec["inherits"].get("objective_campaign_dir", OBJECTIVE_DIR))
    obj = yaml.safe_load((obj_dir / "campaign.yaml").read_text())
    reg = json.loads((obj_dir / "published" / "campaign.registered.json").read_text())
    if reg["campaign_id"] != pinned:
        print(f"error: {obj_dir} is registered as {reg['campaign_id']} but this "
              f"campaign is pinned to {pinned}", file=sys.stderr)
        return 2

    meth = obj["method"]
    cache = campaign / "_work" / "structures"
    ref_path = F.fetch(obj["reference"]["pdb_id"], cache)
    ref_by = S.by_chain(S.parse_pdb(ref_path.read_text()))
    a = obj["reference"]["alpha_chain"]
    b = obj["reference"]["beta_chain"]
    c = obj["reference"]["peptide_chain"]
    groove = obj["reference"]["groove_domains"]
    # F._in_range, not a numeric comparison: resid is a string and may carry an
    # insertion code, which is exactly the trap /cover-track.md records.
    ref_complex = (
        [r for r in ref_by[a] if F._in_range(r.resid, *groove["alpha1"])]
        + [r for r in ref_by[b] if F._in_range(r.resid, *groove["beta1"])]
        + list(ref_by[c]))

    fp = json.loads(Path(spec["inherits"]["footprint_file"]).read_text())
    labels = [f"{r.chain}/{r.resid}/{r.name}" for r in ref_complex]
    want = set(fp["residues"])
    fp_idx = [i for i, lab in enumerate(labels) if lab in want]
    if len(fp_idx) != len(want):
        print("error: footprint residues are not all in the reference complex",
              file=sys.stderr)
        return 2

    probe = float(meth["probe_radius_A"])
    npts = int(meth["sasa_points_per_atom"])
    kw = dict(probe=probe, n_points=npts,
              clash_distance=float(meth["clash_distance_A"]),
              free=S.residue_sasa(ref_complex, probe=probe, n_points=npts))

    complex_coords, _, _ = S.atom_table(ref_complex)
    complex_centroid = complex_coords.mean(axis=0)
    fp_centroid = np.concatenate(
        [ref_complex[i].coords for i in fp_idx]).mean(axis=0)

    nullspec = obj["null_model"]
    per_interface = int(poses) if poses else int(nullspec["poses_per_interface"])
    rng = np.random.default_rng(int(nullspec["seed"]))

    rows, both, coverage_only, specificity_only = [], [], 0, 0
    started = time.time()
    for iface in obj["interfaces"]:
        placed = F.superpose_onto_reference(
            iface, F.fetch(iface["pdb_id"], cache),
            {"alpha1": ref_by[a], "beta1": ref_by[b]}, groove)
        tcr = placed["tcr_residues"]
        made = 0
        for _ in range(per_interface * int(nullspec["max_attempts_per_pose"])):
            if made >= per_interface:
                break
            pose = F.place_random_pose(tcr, complex_coords, fp_centroid,
                                       complex_centroid, rng,
                                       touch=float(meth["touch_distance_A"]))
            if pose is None:
                continue
            sc = F.score_pose(ref_complex, fp_idx, pose, **kw)
            if sc["hard_clashes"] > int(meth["max_clashes_allowed"]):
                continue
            made += 1
            cov_ok = sc["coverage_A2"] >= min_coverage
            spec_ok = sc["specificity"] >= min_specificity
            if cov_ok and spec_ok:
                both.append({"interface": iface["id"],
                             "coverage_A2": sc["coverage_A2"],
                             "specificity": sc["specificity"]})
            elif cov_ok:
                coverage_only += 1
            elif spec_ok:
                specificity_only += 1
            rows.append((sc["coverage_A2"], sc["specificity"]))
        if made < per_interface:
            print(f"warning: {iface['id']} seated only {made} of "
                  f"{per_interface} poses", file=sys.stderr)

    cov = np.array([r[0] for r in rows])
    spe = np.array([r[1] for r in rows])
    report = {
        "campaign_id": json.loads(
            (campaign / "published" / "campaign.registered.json").read_text()
        )["campaign_id"],
        "poses_scored": len(rows),
        "pose_source": {
            "campaign_id": reg["campaign_id"],
            "seed": int(nullspec["seed"]),
            "poses_per_interface": per_interface,
            "interfaces": [i["id"] for i in obj["interfaces"]],
            "procedure": nullspec["description"].strip(),
        },
        "thresholds": {"min_coverage_A2": min_coverage,
                       "min_specificity": min_specificity},
        "clearing_both": len(both),
        "clearing_coverage_only": coverage_only,
        "clearing_specificity_only": specificity_only,
        "registered_limit": (
            f"more than {REGISTERED_LIMIT} of a thousand clearing both means "
            "the conjunction is reachable by chance and the pass criteria are "
            "not a screen"),
        "conjunction_is_a_screen": len(both) <= REGISTERED_LIMIT,
        "examples_clearing_both": both[:20],
        "coverage": {"median": round(float(np.median(cov)), 1),
                     "p95": round(float(np.percentile(cov, 95)), 1),
                     "max": round(float(cov.max()), 1)},
        "specificity": {"median": round(float(np.median(spe)), 4),
                        "p95": round(float(np.percentile(spe, 95)), 4),
                        "max": round(float(spe.max()), 4)},
        "seconds": round(time.time() - started, 1),
    }

    print(f"{report['poses_scored']} random poses of the real receptor, "
          f"{report['pose_source']['campaign_id']}'s own procedure and seed")
    print(f"  coverage  >= {min_coverage}: "
          f"{coverage_only + len(both)} pose(s)")
    print(f"  specificity >= {min_specificity}: "
          f"{specificity_only + len(both)} pose(s)")
    print(f"  BOTH: {len(both)} pose(s)")
    print(f"  coverage median {report['coverage']['median']} A^2, "
          f"p95 {report['coverage']['p95']}, max {report['coverage']['max']}")
    print(f"  specificity median {report['specificity']['median']}, "
          f"p95 {report['specificity']['p95']}, max {report['specificity']['max']}")
    if report["conjunction_is_a_screen"]:
        print(f"PASS: at or under the registered {REGISTERED_LIMIT} of a "
              f"thousand. The conjunction is not reachable by chance.")
    else:
        print(f"OVER THE REGISTERED LIMIT of {REGISTERED_LIMIT}. The "
              f"conjunction is reachable by chance and the pass criteria are "
              f"not a screen; the campaign's verdict must say so.")
    print(f"  {report['seconds']} s")

    if out_path:
        out_path.parent.mkdir(parents=True, exist_ok=True)
        out_path.write_text(json.dumps(report, indent=2))
        print(f"wrote {out_path}")
    return 0


def main(argv: list[str]) -> int:
    if len(argv) < 3 or argv[1] != "null-conjunction":
        print(__doc__)
        return 2
    campaign = Path(argv[2])
    if not (campaign / "campaign.yaml").is_file():
        print(f"error: {campaign}/campaign.yaml not found", file=sys.stderr)
        return 2
    poses = None
    out_path = None
    if "--poses" in argv:
        poses = int(argv[argv.index("--poses") + 1])
    if "--out" in argv:
        out_path = Path(argv[argv.index("--out") + 1])
    return run(campaign, poses, out_path)


if __name__ == "__main__":
    sys.exit(main(sys.argv))
