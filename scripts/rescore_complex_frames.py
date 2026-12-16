#!/usr/bin/env python3
"""Rescore an earlier campaign's predicted complexes under a later campaign's
frame tolerance. No GPU.

WHAT THIS IS FOR

dq8-binder-complex registered `method.max_frame_rmsd_A: 1.0` and applied it to
its predicted complexes. That number was written for the arms where rfd3 COPIES
the target coordinates - the measured frame recovery there is 0.0395 A over 250
designs - and no prediction can meet it: the binder-free target control, which
is as good as this pipeline has ever been, is 1.229 A. So the geometry of all
25 predicted complexes was NOT APPLIED, and the campaign's own write-up says so.

dq8-binder-exposed registers `max_predicted_frame_rmsd_A: 3.0` for predictions,
BEFORE it runs, and campaign 5's 30 predictions are still on disk. Applying the
new tolerance to them costs nothing but CPU and produces the first predicted
coverage and specificity numbers this project has ever had.

WHAT THIS IS NOT

It is not a revision of dq8-binder-complex. That campaign is registered,
published and append-only; its campaign.yaml is not touched and its
published/*.json are not overwritten. This writes a separate report, under a
separate campaign id, and labels every number in it as a rescore. A result
obtained under a threshold the campaign did not register is not that campaign's
result, however much better it looks.

HOW

The source campaign is copied to a scratch directory, the new tolerance is
added there, the copy is re-registered under its own id - which differs from the
source's, because the definition differs - and the ordinary scorer runs over the
original raw predictions. Nothing in the scorer is special-cased.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import shutil
import sys
from pathlib import Path

import yaml

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from dq8screen import fold as FO  # noqa: E402
from dq8screen import footprint as F  # noqa: E402


def rescore(source: Path, tolerance: float, work: Path) -> dict:
    spec_doc = yaml.safe_load((source / "campaign.yaml").read_text())
    was = float(spec_doc["method"]["max_frame_rmsd_A"])
    spec_doc["method"]["max_predicted_frame_rmsd_A"] = float(tolerance)
    spec_doc["name"] = f"{spec_doc['name']}-rescored"

    if work.exists():
        shutil.rmtree(work)
    campaign = work / spec_doc["name"]
    (campaign / "published").mkdir(parents=True)
    (campaign / "campaign.yaml").write_text(yaml.safe_dump(spec_doc,
                                                           sort_keys=True))
    digest = hashlib.sha256(F._canonical(spec_doc).encode()).hexdigest()
    campaign_id = f"{spec_doc['name']}-{digest[:12]}"
    (campaign / "published" / "campaign.registered.json").write_text(json.dumps(
        {"campaign_id": campaign_id, "definition_sha256": digest,
         "definition": spec_doc}, indent=2, sort_keys=True))
    # The scorer reads the designs it is comparing against from the SOURCE's
    # published output, which is left exactly as it is.
    for name in ("designs.json", "prepared.json"):
        src = source / "published" / name
        if src.is_file():
            shutil.copy(src, campaign / "published" / name)
    (campaign / "_work").symlink_to(source / "_work")

    spec_path = campaign / "campaign.yaml"
    out: dict = {
        "rescored_from": spec_doc["name"].removesuffix("-rescored"),
        "source_campaign_id": json.loads(
            (source / "published" / "campaign.registered.json").read_text()
        )["campaign_id"],
        "rescore_campaign_id": campaign_id,
        "registered_tolerance_in_the_source_A": was,
        "tolerance_applied_here_A": float(tolerance),
        "this_is_not_the_source_campaigns_result": (
            "The source campaign registered "
            f"{was} A and its published verdicts stand. These numbers were "
            f"obtained under {tolerance} A, which dq8-binder-exposed registers "
            "for predicted targets before it runs. They are reported as a "
            "rescore and must not be quoted as dq8-binder-complex's result."),
        "arms": {},
    }
    for mode, folds in (("complex", "folds_complex"),
                        ("scramble_complex", "folds_scramble_complex")):
        raw = source / "published" / folds
        if not raw.is_dir():
            continue
        report = FO.score_folds(spec_path, source / "published" / "sequences",
                               raw, mode=mode)
        rows = report["predictions"]
        applied = [r for r in rows if r.get("predicted_complex_clears_geometry")
                   is not None]
        out["arms"][mode] = {
            "scored": report["predictions_scored"],
            "frame_recovered": report["frame_recovered"],
            "geometry_not_applied": report["geometry_not_applied"],
            "geometry_applied": len(applied),
            "clearing_interface_pae": report.get("clearing_interface_pae"),
            "clearing_iptm": report.get("clearing_iptm"),
            "predicted_frame_rmsd_A_median": report.get(
                "predicted_frame_rmsd_A_median"),
            "predicted_coverage_A2": _spread(
                [r["predicted_coverage_A2"] for r in applied], 1),
            "predicted_specificity": _spread(
                [r["predicted_specificity"] for r in applied], 4),
            "predicted_off_footprint_A2": _spread(
                [r["predicted_off_footprint_A2"] for r in applied], 1),
            "clearing_predicted_geometry": sum(
                1 for r in applied if r["predicted_complex_clears_geometry"]),
        }
    return out


def _spread(values: list, digits: int) -> dict | None:
    vals = sorted(v for v in values if v is not None)
    if not vals:
        return None
    mid = len(vals) // 2
    median = (vals[mid] if len(vals) % 2
              else (vals[mid - 1] + vals[mid]) / 2.0)
    return {"n": len(vals), "min": round(vals[0], digits),
            "median": round(median, digits), "max": round(vals[-1], digits)}


def main(argv: list[str]) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("source", nargs="?",
                    default=str(ROOT / "campaigns" / "dq8-binder-complex"))
    ap.add_argument("--tolerance", type=float, default=None,
                    help="default: max_predicted_frame_rmsd_A as "
                         "dq8-binder-exposed registers it")
    ap.add_argument("--work", default="/tmp/dq8-rescore")
    ap.add_argument("--out", default=None,
                    help="where the report goes; default is the campaign that "
                         "registered the tolerance")
    args = ap.parse_args(argv[1:])

    exposed = ROOT / "campaigns" / "dq8-binder-exposed"
    tolerance = args.tolerance
    if tolerance is None:
        doc = yaml.safe_load((exposed / "campaign.yaml").read_text())
        tolerance = float(doc["method"]["max_predicted_frame_rmsd_A"])
        print(f"tolerance {tolerance} A, as {doc['name']} registers it")

    out = rescore(Path(args.source).resolve(), tolerance,
                  Path(args.work).resolve())
    target = Path(args.out) if args.out else (
        exposed / "published" / "rescored_complex_frames.json")
    target.parent.mkdir(parents=True, exist_ok=True)
    target.write_text(json.dumps(out, indent=2) + "\n")

    print(f"\nsource: {out['source_campaign_id']} "
          f"(registered {out['registered_tolerance_in_the_source_A']} A)")
    print(f"rescore: {out['rescore_campaign_id']} "
          f"at {out['tolerance_applied_here_A']} A\n")
    for mode, arm in out["arms"].items():
        print(f"{mode}: {arm['scored']} scored, {arm['geometry_applied']} with "
              f"geometry APPLIED, {arm['geometry_not_applied']} not "
              f"(median frame {arm['predicted_frame_rmsd_A_median']} A)")
        for field in ("predicted_coverage_A2", "predicted_specificity",
                      "predicted_off_footprint_A2"):
            s = arm[field]
            if s:
                print(f"  {field:28s} {s['min']} / {s['median']} / {s['max']} "
                      f"(n={s['n']})")
        print(f"  clearing predicted geometry: "
              f"{arm['clearing_predicted_geometry']} of "
              f"{arm['geometry_applied']}")
        print(f"  interface PAE <= limit: {arm['clearing_interface_pae']}, "
              f"ipTM >= limit: {arm['clearing_iptm']}")
    print(f"\nwritten to {target}")
    print("These are NOT dq8-binder-complex's registered results. "
          "See the note in the file.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main(sys.argv))
