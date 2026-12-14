"""`python -m dq8net.server` -- the work-unit server and the public dashboard."""

from __future__ import annotations

import argparse
import os
import secrets
import signal
import sys
import time
from pathlib import Path

from .api import Api
from .campaigns import build_design_campaign, build_null_campaign
from .http import serve
from .store import Store


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(
        prog="dq8net-server",
        description="Work-unit server for the DQ8 covering-protein objective.")
    ap.add_argument("--db", default="dq8net.sqlite3",
                    help="SQLite file (default dq8net.sqlite3)")
    ap.add_argument("--host", default="127.0.0.1",
                    help="bind address; use 0.0.0.0 to accept volunteers")
    ap.add_argument("--port", type=int, default=8080)
    ap.add_argument("--admin-token", default=os.environ.get("DQ8NET_ADMIN_TOKEN"),
                    help="bearer token for the admin endpoints "
                         "(default: generated and printed once)")
    ap.add_argument("--cache", default="_work/dq8net-cache",
                    help="where downloaded reference structures are kept")
    ap.add_argument("--seed-campaigns", action="store_true",
                    help="register the two DQ8 campaigns if they are absent")
    ap.add_argument("--poses", type=int, default=2000,
                    help="random poses to queue in the calibration campaign")
    ap.add_argument("--poses-per-unit", type=int, default=40,
                    help="poses in one work unit; 40 is a few minutes of CPU")
    ap.add_argument("--quiet", action="store_true", help="no request log")
    args = ap.parse_args(argv)

    store = Store(args.db)
    token = args.admin_token or secrets.token_urlsafe(24)

    if args.seed_campaigns:
        print("preparing reference structures and campaigns ...", flush=True)
        null = build_null_campaign(store, Path(args.cache), poses=args.poses,
                                   poses_per_unit=args.poses_per_unit)
        design = build_design_campaign(store, Path(args.cache))
        for name, out in (("calibration", null), ("binder scoring", design)):
            print(f"  {name}: {out['campaign_id']} "
                  f"({'new' if out.get('created') else 'already registered'}"
                  f"{', ' + str(out['added']) + ' units' if out.get('added') else ''})")
        if "spike_expected" in null:
            e = null["spike_expected"]
            print(f"  known-answer control expects coverage "
                  f"{e['coverage_A2']} A^2, specificity {e['specificity']}")

    api = Api(store, token)
    httpd, _ = serve(api, args.host, args.port, quiet=args.quiet)
    url = f"http://{args.host if args.host != '0.0.0.0' else '127.0.0.1'}:{args.port}"
    print(f"\ndq8net server on {url}")
    print(f"  dashboard   {url}/")
    print(f"  volunteers  dq8net-worker --server {url}")
    if not args.admin_token:
        print(f"  admin token {token}   (set DQ8NET_ADMIN_TOKEN to keep it)")
    stats = store.stats()
    print(f"  queue       {stats['units']['ready']} ready, "
          f"{stats['units']['done']} done, "
          f"{stats['units']['total']} total\n", flush=True)

    stop = False

    def shutdown(*_):
        nonlocal stop
        stop = True

    signal.signal(signal.SIGINT, shutdown)
    signal.signal(signal.SIGTERM, shutdown)
    tick = 0
    while not stop:
        time.sleep(0.25)
        tick += 1
        if tick % 120 == 0:  # every 30 s; leases also reap on every request
            with store.lock:
                store.reap_expired()
    print("stopping")
    httpd.shutdown()
    store.close()
    return 0


if __name__ == "__main__":
    sys.exit(main())
