"""`dq8net-admin` -- the operator's side: campaigns, designs, and a report.

Runs against the database file directly, so it needs no admin token and no
running server. That is deliberate: the operator is whoever has the disk.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

from dq8screen import structure as S

from .server.campaigns import (add_designs, build_design_campaign,
                               build_null_campaign)
from .server.store import Store


def _report(store: Store, campaign_id: str | None) -> dict:
    ids = ([campaign_id] if campaign_id
           else [c["campaign_id"] for c in store.campaigns()])
    out = {"stats": store.stats(), "campaigns": []}
    for cid in ids:
        view = store.campaign_view(cid)
        results = store.results_view(cid, limit=100000)
        items, passing, best = 0, [], None
        for r in results:
            res = r["result"] or {}
            items += res.get("n_items", 0)
            if res.get("passing"):
                passing.append(r["label"] or r["unit_id"])
            cov = res.get("max_coverage_A2")
            if cov is not None and (best is None or cov > best[0]):
                best = (cov, res.get("max_specificity"), r["unit_id"])
        view["scored_candidates"] = items
        view["units_with_a_pass"] = passing
        view["best_coverage"] = (
            {"coverage_A2": best[0], "specificity": best[1], "unit_id": best[2]}
            if best else None)
        view.pop("definition", None)
        out["campaigns"].append(view)
    return out


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(prog="dq8net-admin")
    ap.add_argument("--db", default="dq8net.sqlite3")
    ap.add_argument("--cache", default="_work/dq8net-cache")
    sub = ap.add_subparsers(dest="cmd", required=True)

    p = sub.add_parser("seed", help="register the two DQ8 campaigns")
    p.add_argument("--poses", type=int, default=2000)
    p.add_argument("--poses-per-unit", type=int, default=40)
    p.add_argument("--replication", type=float, default=0.1,
                   help="fraction of units answered twice and compared. On a "
                        "network with one machine, pass 0: nobody can check "
                        "their own answer, so replicated units never finish.")

    p = sub.add_parser(
        "waive-replication",
        help="accept the single answer on units that are waiting for a second "
             "volunteer who is never going to arrive")
    p.add_argument("campaign")

    p = sub.add_parser("designs", help="queue designs from a GPU run")
    p.add_argument("directory",
                   help="a directory of .pdb / .cif / .cif.gz designs")
    p.add_argument("--campaign", default=None,
                   help="campaign id (default: the binder-scoring campaign)")
    p.add_argument("--per-unit", type=int, default=8)

    p = sub.add_parser("state", help="open, pause or close a campaign")
    p.add_argument("campaign")
    p.add_argument("value", choices=["open", "paused", "closed"])

    p = sub.add_parser("report", help="what the network has established")
    p.add_argument("--campaign", default=None)
    p.add_argument("--json", action="store_true")

    sub.add_parser("campaigns", help="list campaigns")

    args = ap.parse_args(argv)
    store = Store(args.db)

    if args.cmd == "seed":
        null = build_null_campaign(store, Path(args.cache), poses=args.poses,
                                   poses_per_unit=args.poses_per_unit,
                                   replication_fraction=args.replication)
        design = build_design_campaign(store, Path(args.cache))
        print(json.dumps({"calibration": null, "binder_scoring": design},
                         indent=2))
        return 0

    if args.cmd == "designs":
        cid = args.campaign
        if not cid:
            matches = [c["campaign_id"] for c in store.campaigns()
                       if c["name"] == "dq8net-binder-score"]
            if not matches:
                print("no binder-scoring campaign; run `dq8net-admin seed` "
                      "first", file=sys.stderr)
                return 2
            cid = matches[0]
        root = Path(args.directory)
        paths = sorted(p for pattern in S.STRUCTURE_SUFFIXES
                       for p in root.rglob(pattern))
        if not paths:
            print(f"no structures under {root} (looked for "
                  f"{', '.join(S.STRUCTURE_SUFFIXES)})", file=sys.stderr)
            return 2
        out = add_designs(store, cid, paths, designs_per_unit=args.per_unit)
        print(json.dumps({**out, "designs": len(paths)}, indent=2))
        return 0

    if args.cmd == "waive-replication":
        out = store.waive_replication(args.campaign)
        print(json.dumps(out, indent=2))
        if out["units_closed"]:
            print("\nRecorded on the campaign: these units carry one answer, "
                  "not two.\nThe published record says so.")
        return 0

    if args.cmd == "state":
        store.set_campaign_state(args.campaign, args.value)
        print(f"{args.campaign}: {args.value}")
        return 0

    if args.cmd == "campaigns":
        for c in store.campaigns():
            u = c["units"]
            print(f"{c['campaign_id']:<34} {c['state']:<7} "
                  f"{u['done']:>6}/{u['total']:<6} done  {c['question'][:60]}")
        return 0

    if args.cmd == "report":
        rep = _report(store, args.campaign)
        if args.json:
            print(json.dumps(rep, indent=2))
            return 0
        s = rep["stats"]
        print(f"units  {s['units']['done']} done, {s['units']['ready']} ready, "
              f"{s['units']['leased']} out, {s['units']['failed']} unresolved")
        print(f"people {s['workers']['registered']} registered, "
              f"{s['workers']['active_10min']} active, "
              f"{s['workers']['quarantined']} quarantined")
        print(f"time   {s['compute_seconds'] / 3600:.2f} compute hours\n")
        for c in rep["campaigns"]:
            print(f"{c['campaign_id']}  [{c['state']}]")
            print(f"  {c['scored_candidates']} candidates scored in "
                  f"{c['units']['done']} units")
            best = c["best_coverage"]
            if best:
                print(f"  best coverage {best['coverage_A2']} A^2 at "
                      f"specificity {best['specificity']} (unit "
                      f"{best['unit_id']})")
            held = c["units"].get("awaiting_replica", 0)
            if held:
                print(f"  {held} unit(s) answered once, waiting for a second "
                      f"volunteer (dq8net-admin waive-replication {c['campaign_id']}"
                      " accepts them as they are)")
            n = len(c["units_with_a_pass"])
            print(f"  units containing a candidate that passed every "
                  f"criterion: {n}")
            if n:
                print("  REGISTERED RESPONSE: treat as a suspected bug until "
                      "an independent forward fold says otherwise.")
            print()
        return 0
    return 2


if __name__ == "__main__":
    sys.exit(main())
