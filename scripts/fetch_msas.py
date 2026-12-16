#!/usr/bin/env python3
"""Download the reference structure's alignments and crop them to a campaign.

Campaign 4's target control failed because RoseTTAFold3 folded DQ8 from
sequence alone to 18.5 A from its crystal structure. A de novo binder has no
homologs and stays single-sequence; the target does not have to. This fetches
the published alignments for the reference's own chains and writes one a3m per
target chain whose query row is exactly the sequence that chain will be given.

Reads nothing from the network but the bucket pinned in data/msa_sources.json,
by size and SHA-256. Needs no GPU and no rc-foundry, so the cheap box can do it
alongside scripts/fetch_assets.sh.

    python3 scripts/fetch_msas.py [campaign_dir] [--assets DIR] [--force]

Writes DIR/dq8-msas/<pdb_id>_<chain>_<source>.a3m (the downloads, shared by
every campaign on this reference) and <campaign>/_work/msas/<chain>.a3m (the
cropped alignments the fold inputs point at).
"""

from __future__ import annotations

import argparse
import hashlib
import json
import sys
import urllib.error
import urllib.request
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

PINNED = ROOT / "data" / "msa_sources.json"
CHUNK = 1 << 20


def sha256_of(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(CHUNK), b""):
            digest.update(block)
    return digest.hexdigest()


def fetch_one(url: str, dest: Path, expect: dict, force: bool) -> str:
    """Download one alignment unless it is already here and correct."""
    if dest.is_file() and not force:
        size = dest.stat().st_size
        if size == expect["bytes"] and sha256_of(dest) == expect["sha256"]:
            return "already here"
        # An a3m that is the wrong size is not a parse error downstream, it is
        # a shallower alignment, so a mismatch is always re-downloaded.
        dest.unlink()
    dest.parent.mkdir(parents=True, exist_ok=True)
    tmp = dest.with_suffix(dest.suffix + ".part")
    try:
        with urllib.request.urlopen(url, timeout=180) as response, \
                tmp.open("wb") as handle:
            while block := response.read(CHUNK):
                handle.write(block)
    except (urllib.error.URLError, TimeoutError) as exc:
        tmp.unlink(missing_ok=True)
        raise SystemExit(f"could not download {url}: {exc}") from exc
    size = tmp.stat().st_size
    if size != expect["bytes"]:
        tmp.unlink()
        raise SystemExit(
            f"{dest.name}: got {size} bytes, expected {expect['bytes']}. "
            "The pin in data/msa_sources.json and the bucket disagree; a "
            "shorter file here is a shallower alignment, not an error you "
            "would see later.")
    got = sha256_of(tmp)
    if got != expect["sha256"]:
        tmp.unlink()
        raise SystemExit(
            f"{dest.name}: SHA-256 mismatch.\n  got      {got}\n  "
            f"expected {expect['sha256']}")
    tmp.rename(dest)
    return "downloaded and verified"


def main(argv: list[str]) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("campaign", nargs="?",
                    default=str(ROOT / "campaigns" / "dq8-binder-complex"))
    ap.add_argument("--assets", default=".",
                    help="where dq8-msas/ goes; the same DIR fetch_assets.sh uses")
    ap.add_argument("--force", action="store_true")
    ap.add_argument("--download-only", action="store_true",
                    help="fetch the a3m files and stop. The crop needs the "
                         "campaign's own target chains, so a prefetch box that "
                         "has no checkout cannot do it and should not pretend "
                         "to: a crop one column out would be worse than none.")
    args = ap.parse_args(argv[1:])

    pinned = json.loads(PINNED.read_text())
    downloads = Path(args.assets).resolve() / "dq8-msas"
    campaign = Path(args.campaign).resolve()

    print(f"alignments -> {downloads}")
    for key, expect in pinned["files"].items():
        chain_dir, _, filename = key.split("/")
        source = filename[: -len(".a3m")]
        dest = downloads / f"{chain_dir}_{source}.a3m"
        url = f"{pinned['bucket']}/{pinned['prefix']}/{key}"
        print(f"  {dest.name:34s} {fetch_one(url, dest, expect, args.force)}")

    if args.download_only:
        print(f"\n{len(pinned['files'])} file(s) in {downloads}, verified "
              "against their pinned sha256. Crop them with this same script on "
              "the box that has the campaign.")
        return 0

    from dq8screen import msa as M  # after the download, so a failure is clean

    out = campaign / "_work" / "msas"
    report = M.write_campaign_msas(campaign / "campaign.yaml", downloads, out)
    print(f"\ncropped to {campaign.name}'s target chains -> {out}")
    for chain, info in report["chains"].items():
        print(f"  chain {chain}: {info['rows']:5d} rows over "
              f"{info['columns']:3d} columns "
              f"(read {info['rows_read']}, dropped {info['dropped_all_gap']} "
              f"all-gap and {info['dropped_duplicate']} duplicate, "
              f"{info['taxon_ids_added']} taxon ids added)")
    for chain, why in report["skipped"].items():
        print(f"  chain {chain}: NOT WRITTEN - {why}")
    if not report["written"]:
        raise SystemExit(
            "no alignment was written for any chain. The complex arm would be "
            "no better off than campaign 4; do not run it.")
    print(f"\n{len(report['written'])} chain(s) will be folded with an "
          "alignment; the binder stays single-sequence, as it must.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main(sys.argv))
