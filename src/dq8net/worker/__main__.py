"""`python -m dq8net.worker` -- donate compute, with or without a window.

    dq8net-worker                       desktop app, opens the control panel
    dq8net-worker --headless            a server, a Raspberry Pi, a cron job
    dq8net-worker --once                run one unit and stop (a smoke test)
"""

from __future__ import annotations

import argparse
import secrets
import signal
import sys
import time
import webbrowser
from pathlib import Path

from .app import serve_panel
from .client import Client
from .engine import Engine, default_threads, state_dir_for

DEFAULT_SERVER = "http://127.0.0.1:8080"


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(
        prog="dq8net-worker",
        description="Donate CPU time to the HLA-DQ8 covering-protein search.")
    ap.add_argument("--server", default=DEFAULT_SERVER,
                    help=f"work-unit server (default {DEFAULT_SERVER})")
    ap.add_argument("--name", default=None,
                    help="how this machine appears on the contributors list")
    ap.add_argument("--threads", type=int, default=0,
                    help="worker threads (default: half the cores)")
    ap.add_argument("--campaign", default=None,
                    help="take work only from this campaign id")
    ap.add_argument("--headless", action="store_true",
                    help="no control panel, no browser; log to stdout")
    ap.add_argument("--once", action="store_true",
                    help="run a single work unit and exit")
    ap.add_argument("--max-units", type=int, default=0,
                    help="stop after this many units (0 = no limit)")
    ap.add_argument("--panel-port", type=int, default=8765)
    ap.add_argument("--no-browser", action="store_true",
                    help="start the panel but do not open a window")
    ap.add_argument("--state-dir", default=None,
                    help="where identity and cached inputs live")
    args = ap.parse_args(argv)

    state = Path(args.state_dir) if args.state_dir else state_dir_for(args.server)
    client = Client(args.server, state_dir=state, name=args.name)
    threads = args.threads or default_threads()
    engine = Engine(client, threads=1 if args.once else threads,
                    campaign_id=args.campaign,
                    max_units=1 if args.once else args.max_units)

    print(f"dq8net worker {args.server}")
    print(f"  identity and cache in {state}")

    stop = False

    def shutdown(*_):
        nonlocal stop
        stop = True

    signal.signal(signal.SIGINT, shutdown)
    signal.signal(signal.SIGTERM, shutdown)

    httpd = None
    if not (args.headless or args.once):
        token = secrets.token_urlsafe(12)
        httpd, _, url = serve_panel(engine, port=args.panel_port, token=token)
        print(f"  control panel {url}")
        if not args.no_browser:
            try:
                webbrowser.open(url)
            except Exception:  # noqa: BLE001 - a headless desktop is fine
                print("  (could not open a browser; the link above works)")
    engine.start()

    seen = 0
    try:
        while not stop:
            time.sleep(0.5)
            if httpd is None:
                # Headless, or a single unit: the program's life is the work's.
                entries = list(engine.log)
                new = len(entries) - seen
                for entry in reversed(entries[:new]) if new > 0 else []:
                    print(f"  [{entry['level']}] {entry['text']}", flush=True)
                seen = len(entries)
                if not engine.is_running():
                    break
            # With a panel open, Stop means stop donating, not quit: the page
            # offers a Start button and it has to work. Ctrl-C quits.
    finally:
        engine.stop()
        if httpd is not None:
            httpd.shutdown()
    t = engine.totals
    print(f"\n  {t['units']} units, {t['items']} candidates scored, "
          f"{t['credit']:.0f} credit, {t['seconds']:.0f}s of compute, "
          f"{t['errors']} errors")
    return 0 if t["errors"] == 0 or t["units"] else 1


if __name__ == "__main__":
    sys.exit(main())
