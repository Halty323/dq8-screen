#!/usr/bin/env python3
"""Check that downloaded checkpoints are the size the server says they are.

`foundry install` decides a checkpoint is present by asking whether the file
exists. It does not look at the size, and `RegisteredCheckpoint.sha256` is
`None` for every entry, so nothing is verified. A download interrupted partway
therefore leaves a stub that `foundry install` skips forever, reporting
"Installation complete!" over it.

That is not hypothetical: a run of the pilot found `rfd3_latest.ckpt` at 27 MB
instead of 2.7 GB, and the design step died with no useful message, after the
GPU had been rented and the environment built.

Usage:  python3 scripts/verify_checkpoints.py CKPT_DIR NAME [NAME ...]

NAME is a registered checkpoint name: rfd3, proteinmpnn, solublempnn, ...
Exit 0 if every named checkpoint matches the server's Content-Length.
Exit 1 if any is missing or the wrong size (so the caller can re-download).
Exit 0 with a note if the server declines to give a length - an unverifiable
checkpoint is not the same as a bad one, and this must not invent a failure.
"""

from __future__ import annotations

import sys
import urllib.error
import urllib.request
from pathlib import Path

TIMEOUT_S = 30


def registry() -> dict:
    """Both registries, merged. Imported lazily so the error is legible."""
    merged = {}
    try:
        from rfd3.checkpoints import REGISTERED_CHECKPOINTS as RFD3
        merged.update(RFD3)
    except Exception as exc:  # pragma: no cover - depends on the install
        print(f"note: could not read rfd3's checkpoint registry: {exc}")
    try:
        from mpnn.checkpoints import REGISTERED_CHECKPOINTS as MPNN
        merged.update(MPNN)
    except Exception as exc:  # pragma: no cover
        print(f"note: could not read mpnn's checkpoint registry: {exc}")
    return merged


def remote_size(url: str) -> int | None:
    """Content-Length for `url`, or None if the server will not say."""
    request = urllib.request.Request(url, method="HEAD")
    try:
        with urllib.request.urlopen(request, timeout=TIMEOUT_S) as response:
            length = response.headers.get("Content-Length")
    except (urllib.error.URLError, OSError) as exc:
        print(f"note: HEAD {url} failed ({exc}); cannot verify size")
        return None
    if length is None or not length.isdigit():
        return None
    return int(length)


def main(argv: list[str]) -> int:
    if len(argv) < 3:
        print(__doc__)
        return 2
    ckpt_dir = Path(argv[1])
    names = argv[2:]

    known = registry()
    bad = []
    for name in names:
        entry = known.get(name)
        if entry is None:
            print(f"BAD  {name}: not a registered checkpoint name")
            bad.append(name)
            continue

        path = ckpt_dir / entry.filename
        if not path.is_file():
            print(f"BAD  {name}: {path} is missing")
            bad.append(name)
            continue

        local = path.stat().st_size
        expected = remote_size(entry.url)
        if expected is None:
            print(f"??   {name}: {local:,} bytes on disk, server gave no length")
            continue
        if local != expected:
            print(f"BAD  {name}: {local:,} bytes on disk, "
                  f"{expected:,} expected ({100.0 * local / expected:.1f}%)")
            bad.append(name)
            continue
        print(f"ok   {name}: {local:,} bytes")

    if bad:
        print(f"\n{len(bad)} checkpoint(s) wrong: {', '.join(bad)}")
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv))
