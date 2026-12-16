#!/usr/bin/env python3
"""Where does a design's off-footprint area land?

Campaign 5 settled that binder LENGTH is not the lever: shortening 60-85 aa to
50-70 aa moved neither spill nor coverage. What it did not say is where the
spill goes. Specificity is the criterion the screen dies on (4 of 250 designs
across campaigns 4 and 5 clear it, and only one of those four also clears
coverage), and specificity falls only when a binder buries area OFF the
footprint. So the question that chooses the next lever is: is the spill spread
thinly over the whole receptor, or concentrated on a few residues next door to
the footprint?

A concentrated spill is directable - it can be named in a campaign as a surface
to avoid. A diffuse one is not, and would mean the objective is asking for a
binder shaped more precisely than this generator can make.

This reads designs that have already been scored and published. It costs no GPU
and recomputes nothing about the campaign's verdicts: the per-residue buried
areas it reports are the same numbers score_pose sums into coverage and
specificity, just not summed.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import yaml

from dq8screen import design as D
from dq8screen import footprint as F
from dq8screen import structure as S


def reference_complex(spec: dict, cache: Path) -> tuple[list, list[int], np.ndarray]:
    """The reference complex, the footprint's indices into it, and free SASA."""
    fp = json.loads(Path(spec["inherits"]["footprint_file"]).read_text())
    ref_path = F.fetch(spec["reference"]["pdb_id"], cache)
    ref_by = S.by_chain(S.parse_pdb(ref_path.read_text()))
    kept = D._groove_residues(ref_by, spec)
    ref_complex = [r for rs in kept.values() for r in rs]
    labels = [f"{r.chain}/{r.resid}/{r.name}" for r in ref_complex]
    want = set(fp["residues"])
    fp_idx = [i for i, lab in enumerate(labels) if lab in want]
    if len(fp_idx) != len(want):
        raise SystemExit("footprint residues are not all in the reference")
    meth = spec["method"]
    free = S.residue_sasa(ref_complex, probe=float(meth["probe_radius_A"]),
                          n_points=int(meth["sasa_points_per_atom"]))
    return ref_complex, fp_idx, free


def buried_per_residue(ref_complex: list, binder: list, free: np.ndarray,
                       probe: float, npts: int) -> np.ndarray:
    """score_pose's `buried` array, which it sums and throws away."""
    near = F._residues_near(ref_complex, binder)
    buried = np.zeros(len(ref_complex))
    if near:
        bound = S.residue_sasa(ref_complex, probe=probe, n_points=npts,
                              of=near, context=binder)
        buried[near] = free[near] - bound[near]
    return buried


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("campaigns", nargs="+",
                    help="campaign directories whose published designs to read")
    ap.add_argument("--out", default=None, help="write the report here as JSON")
    ap.add_argument("--limit", type=int, default=0,
                    help="only the first N designs of each campaign (for a smoke test)")
    args = ap.parse_args()

    per_campaign = []
    spill_totals: dict[str, float] = {}
    spill_counts: dict[str, int] = {}
    cover_totals: dict[str, float] = {}
    n_designs = 0

    for cdir in args.campaigns:
        root = Path(cdir)
        spec = yaml.safe_load((root / "campaign.yaml").read_text())
        cache = root / "_work" / "structures"
        ref_complex, fp_idx, free = reference_complex(spec, cache)
        labels = [f"{r.chain}/{r.resid}/{r.name}" for r in ref_complex]
        fp_set = set(fp_idx)
        meth = spec["method"]
        probe, npts = float(meth["probe_radius_A"]), int(meth["sasa_points_per_atom"])

        paths = sorted({p for pattern in S.STRUCTURE_SUFFIXES
                        for p in (root / "published" / "designs").glob(pattern)})
        if args.limit:
            paths = paths[:args.limit]
        rows = []
        for p in paths:
            try:
                mapped = D.map_design(S.read_structure(p), ref_complex,
                                      max_rmsd_A=float(meth["max_frame_rmsd_A"]))
            except (D.DesignError, S.StructureError):
                continue
            buried = buried_per_residue(ref_complex, mapped["binder"], free,
                                        probe, npts)
            off = [(labels[i], float(buried[i])) for i in range(len(buried))
                   if i not in fp_set and buried[i] > 0.0]
            off.sort(key=lambda kv: -kv[1])
            off_total = sum(v for _, v in off)
            for lab, v in off:
                spill_totals[lab] = spill_totals.get(lab, 0.0) + v
                spill_counts[lab] = spill_counts.get(lab, 0) + 1
            for i in fp_idx:
                if buried[i] > 0:
                    cover_totals[labels[i]] = cover_totals.get(labels[i], 0.0) + float(buried[i])
            top = off[:5]
            rows.append({
                "design": p.name,
                "off_footprint_A2": round(off_total, 1),
                "off_footprint_residues": len(off),
                "top5_share": round(sum(v for _, v in top) / off_total, 3)
                              if off_total > 0 else None,
                "top5": [[lab, round(v, 1)] for lab, v in top],
            })
            n_designs += 1
        per_campaign.append({"campaign": root.name, "designs": rows})

    ranked = sorted(spill_totals.items(), key=lambda kv: -kv[1])
    grand = sum(spill_totals.values())
    report = {
        "designs_analysed": n_designs,
        "off_footprint_A2_total": round(grand, 1),
        "off_footprint_residues_touched": len(spill_totals),
        "spill_ranked": [
            {"residue": lab,
             "mean_A2_per_design": round(v / n_designs, 2),
             "share_of_all_spill": round(v / grand, 4),
             "designs_touching": spill_counts[lab],
             "on_footprint": False}
            for lab, v in ranked],
        "cumulative_share_top": {
            str(k): round(sum(v for _, v in ranked[:k]) / grand, 4)
            for k in (1, 3, 5, 10, 20, 30) if k <= len(ranked)},
        "per_campaign": per_campaign,
    }
    text = json.dumps(report, indent=1)
    if args.out:
        Path(args.out).write_text(text + "\n")

    print(f"{n_designs} designs, {round(grand,1)} A^2 of off-footprint area in total, "
          f"on {len(spill_totals)} receptor residues")
    print("cumulative share of all spill, by the worst N residues:")
    for k, v in report["cumulative_share_top"].items():
        print(f"  top {k:>2}: {v:.1%}")
    print("worst 15 residues (mean A^2 a design, how many designs touch them):")
    for e in report["spill_ranked"][:15]:
        print(f"  {e['residue']:<16} {e['mean_A2_per_design']:>7.2f}  "
              f"{e['designs_touching']:>4}/{n_designs}  {e['share_of_all_spill']:.1%}")


if __name__ == "__main__":
    main()
