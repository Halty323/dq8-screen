"""Receptor preparation: structure in, docking box out.

Everything here is derived from the deposited structure and re-checked against
the campaign definition. Nothing is hand-placed at run time, so a second person
running this gets the same receptor and the same box.
"""

from __future__ import annotations

import hashlib
import json
import subprocess
import urllib.request
from pathlib import Path

import numpy as np

from .campaign import Campaign, CampaignError

RCSB = "https://files.rcsb.org/download/{pdb_id}.pdb"
# A deleted incomplete residue nearer than this to the box centre would change
# the pocket, so the run stops instead.
MIN_SAFE_DISTANCE_A = 15.0


def fetch_structure(pdb_id: str, dest: Path) -> Path:
    dest.parent.mkdir(parents=True, exist_ok=True)
    if dest.exists():
        return dest
    url = RCSB.format(pdb_id=pdb_id.upper())
    with urllib.request.urlopen(url, timeout=120) as r:
        data = r.read()
    if not data.startswith(b"HEADER") and b"ATOM" not in data[:4000]:
        raise CampaignError(f"{url} did not return a PDB file")
    dest.write_bytes(data)
    return dest


def _atoms(pdb: Path, chains: set[str] | None = None):
    for line in pdb.read_text().splitlines():
        if not line.startswith("ATOM"):
            continue
        if chains is not None and line[21] not in chains:
            continue
        yield line


def _coords(lines) -> np.ndarray:
    return np.array([[float(l[30:38]), float(l[38:46]), float(l[46:54])] for l in lines])


def split_receptor(pdb: Path, campaign: Campaign, out: Path) -> Path:
    """Write the receptor chains only: no peptide, no waters, no sugars."""
    keep_chains = set(campaign.spec["target"]["receptor_chains"])
    lines = [l + "\n" for l in pdb.read_text().splitlines()
             if (l.startswith("ATOM") and l[21] in keep_chains)
             or (l.startswith("TER") and len(l) > 21 and l[21] in keep_chains)]
    if not lines:
        raise CampaignError(f"no atoms for chains {sorted(keep_chains)} in {pdb}")
    out.write_text("".join(lines) + "END\n")
    return out


def recompute_box_center(pdb: Path, campaign: Campaign) -> np.ndarray:
    """Recompute the pocket centre from the structure, exactly as the campaign
    says it was derived, and check it against the recorded value."""
    site = campaign.spec["site"]
    stripped = campaign.spec["target"]["stripped_chains"]
    if len(stripped) != 1:
        raise CampaignError("expected exactly one stripped peptide chain")
    pep_chain = stripped[0]

    by_res: dict[int, list] = {}
    for line in _atoms(pdb, {pep_chain}):
        by_res.setdefault(int(line[22:26]), []).append(line)
    if not by_res:
        raise CampaignError(f"peptide chain {pep_chain} not found in {pdb}")

    # "peptide chain C residues 1-5 centroid"
    lo, hi = 1, 5
    sel = [l for ri, ls in by_res.items() if lo <= ri <= hi for l in ls]
    if not sel:
        raise CampaignError(f"peptide residues {lo}-{hi} not found")
    centre = _coords(sel).mean(axis=0)

    recorded = np.array(site["box_center"], dtype=float)
    tol = float(site.get("center_tolerance", 0.5))
    drift = float(np.linalg.norm(centre - recorded))
    if drift > tol:
        raise CampaignError(
            f"pocket centre recomputed from the structure is {centre.round(2).tolist()}, "
            f"but campaign.yaml records {recorded.tolist()} ({drift:.2f} A apart, "
            f"tolerance {tol}). Fix the definition rather than the structure."
        )
    return recorded


def check_deleted_residues_are_remote(pdb: Path, campaign: Campaign,
                                      centre: np.ndarray) -> dict[str, float]:
    """Incomplete residues get dropped during preparation. Prove they are
    nowhere near the pocket before allowing that."""
    wanted = campaign.spec["target"].get("deleted_incomplete_residues", [])
    by_key: dict[str, list] = {}
    for line in _atoms(pdb):
        key = f"{line[21]}:{line[22:26].strip()}"
        if key in wanted:
            by_key.setdefault(key, []).append(line)

    distances: dict[str, float] = {}
    for key in wanted:
        lines = by_key.get(key)
        if not lines:
            continue  # not present in this structure; nothing to delete
        d = float(np.linalg.norm(_coords(lines) - centre, axis=1).min())
        distances[key] = round(d, 1)
        if d < MIN_SAFE_DISTANCE_A:
            raise CampaignError(
                f"residue {key} has missing atoms and sits {d:.1f} A from the "
                f"pocket centre (limit {MIN_SAFE_DISTANCE_A} A). Deleting it would "
                "change the site being screened."
            )
    return distances


def sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def prepare(campaign: Campaign, vina_binary: Path | None = None) -> dict:
    """Fetch, strip, verify, and write the receptor PDBQT plus the Vina box."""
    work = campaign.work_dir
    work.mkdir(parents=True, exist_ok=True)

    pdb_id = campaign.spec["target"]["pdb_id"]
    raw = fetch_structure(pdb_id, work / f"{pdb_id}.pdb")
    centre = recompute_box_center(raw, campaign)
    distances = check_deleted_residues_are_remote(raw, campaign, centre)

    receptor_pdb = split_receptor(raw, campaign, work / "receptor.pdb")
    size = campaign.spec["site"]["box_size"]

    cmd = [
        "mk_prepare_receptor.py",
        "--read_pdb", str(receptor_pdb),
        "-o", str(work / "receptor"),
        "-p", "-v", "-a",
        "--default_altloc", "A",
        "--box_center", *[str(v) for v in centre],
        "--box_size", *[str(v) for v in size],
    ]
    proc = subprocess.run(cmd, capture_output=True, text=True)
    pdbqt = work / "receptor.pdbqt"
    if not pdbqt.exists():
        raise CampaignError(
            "receptor preparation failed:\n" + (proc.stdout or "") + (proc.stderr or "")
        )

    record = {
        "pdb_id": pdb_id,
        "source_url": RCSB.format(pdb_id=pdb_id.upper()),
        "structure_sha256": sha256(raw),
        "receptor_pdbqt_sha256": sha256(pdbqt),
        "box_center": centre.tolist(),
        "box_size": list(size),
        "deleted_residue_distances_A": distances,
        "receptor_atom_count": sum(
            1 for l in pdbqt.read_text().splitlines() if l.startswith("ATOM")
        ),
    }
    if vina_binary is not None and Path(vina_binary).exists():
        record["payload_sha256"] = sha256(Path(vina_binary))

    (work / "receptor.json").write_text(json.dumps(record, indent=2, sort_keys=True))
    return record
