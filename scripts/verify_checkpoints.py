#!/usr/bin/env python3
"""Check that downloaded checkpoints are the files they are supposed to be.

`foundry install` decides a checkpoint is present by asking whether the file
exists. It does not look at the size, and `RegisteredCheckpoint.sha256` is
`None` for every entry, so nothing is verified. A download interrupted partway
therefore leaves a stub that `foundry install` skips forever, reporting
"Installation complete!" over it.

That is not hypothetical: a run of the pilot found `rfd3_latest.ckpt` at 27 MB
instead of 2.7 GB, and the design step died with no useful message, after the
GPU had been rented and the environment built.

So this checks three different things, and each catches something the others
do not:

  size against the server   catches a truncated download, the failure actually
                            observed, and costs one HEAD request
  size and hash against     catches a file that is the right size and the
  data/checkpoints.json     wrong file, and needs no network at all
  url against the           catches upstream MOVING a checkpoint, which would
  installed package         otherwise make our pinned table quietly wrong

Usage:
  python3 scripts/verify_checkpoints.py CKPT_DIR NAME [NAME ...] [--hash]

NAME is a registered checkpoint name: rfd3, rf3, proteinmpnn, solublempnn, ...
`--hash` adds the local SHA-256 check, which reads the whole file: about 20
seconds for 5.7 GB, so it is off by default on a box that bills by the hour
and on by default in fetch_assets.sh, which runs somewhere cheap.

Exit 0 if every named checkpoint is good.
Exit 1 if any is missing, the wrong size, or the wrong hash, so the caller can
re-download. A server that declines to give a Content-Length is reported and
not counted as a failure: an unverifiable checkpoint is not the same as a bad
one, and this must not invent a failure. A mismatch between our pinned table
and the installed package IS a failure, because carrying on would mean
checking a file against a URL that no longer serves it.
"""

from __future__ import annotations

import hashlib
import json
import sys
import urllib.error
import urllib.request
from pathlib import Path

TIMEOUT_S = 30
PINNED = Path(__file__).resolve().parent.parent / "data" / "checkpoints.json"


def pinned_table() -> dict:
    """Our own pinned sizes and hashes, or {} if the file is not beside us."""
    try:
        doc = json.loads(PINNED.read_text())
    except (OSError, ValueError) as exc:
        print(f"note: could not read {PINNED}: {exc}")
        return {}
    table = dict(doc.get("checkpoints", {}))
    for name, entry in doc.get("not_used_here", {}).items():
        if isinstance(entry, dict) and "url" in entry:
            table.setdefault(name, entry)
    return table


def installed_registry() -> dict:
    """Every registry rc-foundry ships, merged. Empty if it is not installed.

    Not an error: this script is also run from a CPU-only box that has the
    checkpoints on a volume and no rc-foundry at all.
    """
    merged = {}
    for module, label in (("rfd3.checkpoints", "rfd3"),
                          ("mpnn.checkpoints", "mpnn"),
                          ("rf3.checkpoints", "rf3")):
        try:
            mod = __import__(module, fromlist=["REGISTERED_CHECKPOINTS"])
            merged.update(mod.REGISTERED_CHECKPOINTS)
        except Exception as exc:  # pragma: no cover - depends on the install
            print(f"note: no {label} checkpoint registry here ({exc.__class__.__name__})")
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


def sha256_of(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def resolve(name: str, pinned: dict, installed: dict) -> tuple[dict | None, str | None]:
    """Our pinned entry for `name`, and a complaint if upstream disagrees.

    The installed package is the authority on where a checkpoint lives; our
    table is the authority on what it should contain. If they disagree about
    the URL or the filename, upstream has moved the file and the pinned size
    and hash no longer describe what would be downloaded, so say so loudly
    rather than verify against a stale pin.
    """
    mine = pinned.get(name)
    theirs = installed.get(name)

    if mine is None and theirs is None:
        return None, f"{name}: not a registered checkpoint name"
    if mine is None:
        # Installed but not pinned: usable, with no hash to check against.
        return {"filename": theirs.filename, "url": theirs.url,
                "bytes": None, "sha256": None}, None
    if theirs is None:
        return mine, None

    if theirs.url != mine["url"] or theirs.filename != mine["filename"]:
        return mine, (
            f"{name}: the installed package no longer points where "
            f"data/checkpoints.json does.\n"
            f"       pinned:    {mine['filename']} <- {mine['url']}\n"
            f"       installed: {theirs.filename} <- {theirs.url}\n"
            f"       The pinned size and hash describe a different file. "
            f"Re-measure before trusting either.")
    return mine, None


def main(argv: list[str]) -> int:
    args = [a for a in argv[1:] if not a.startswith("--")]
    want_hash = "--hash" in argv[1:]
    unknown = [a for a in argv[1:] if a.startswith("--") and a != "--hash"]
    if unknown:
        print(f"unknown option(s): {', '.join(unknown)}\n")
        print(__doc__)
        return 2
    if len(args) < 2:
        print(__doc__)
        return 2

    ckpt_dir = Path(args[0])
    names = args[1:]
    pinned = pinned_table()
    installed = installed_registry()

    bad = []
    for name in names:
        entry, complaint = resolve(name, pinned, installed)
        if complaint:
            print(f"BAD  {complaint}")
            bad.append(name)
            continue
        assert entry is not None

        path = ckpt_dir / entry["filename"]
        if not path.is_file():
            print(f"BAD  {name}: {path} is missing")
            bad.append(name)
            continue

        local = path.stat().st_size

        # Our pin first: it needs no network and is the stricter of the two.
        if entry.get("bytes") is not None and local != entry["bytes"]:
            print(f"BAD  {name}: {local:,} bytes on disk, "
                  f"{entry['bytes']:,} pinned "
                  f"({100.0 * local / entry['bytes']:.1f}%)")
            bad.append(name)
            continue

        expected = remote_size(entry["url"])
        if expected is None:
            if entry.get("bytes") is None:
                print(f"??   {name}: {local:,} bytes on disk, nothing to check it against")
                continue
            print(f"ok   {name}: {local:,} bytes (pinned; server gave no length)")
        elif local != expected:
            print(f"BAD  {name}: {local:,} bytes on disk, "
                  f"{expected:,} on the server "
                  f"({100.0 * local / expected:.1f}%)")
            bad.append(name)
            continue
        else:
            print(f"ok   {name}: {local:,} bytes")

        if want_hash:
            want = entry.get("sha256")
            if not want:
                print(f"     {name}: no hash pinned; computed {sha256_of(path)}")
            else:
                got = sha256_of(path)
                if got != want:
                    print(f"BAD  {name}: right size, wrong file.\n"
                          f"       on disk:  {got}\n"
                          f"       expected: {want}")
                    bad.append(name)
                else:
                    print(f"ok   {name}: sha256 matches")

    if bad:
        print(f"\n{len(bad)} checkpoint(s) wrong: {', '.join(sorted(set(bad)))}")
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv))
