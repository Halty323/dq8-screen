"""Run one work unit.

A work unit is self-contained: a slice of the library, the receptor, the box.
It needs no network while it runs and returns kilobytes, not trajectories.
Results are keyed by (campaign_id, unit, ligand, client) so a unit that runs
on five machines produces five comparable records and overwrites nothing.
"""

from __future__ import annotations

import json
import os
import platform
import re
import socket
import subprocess
import time
from datetime import datetime, timezone
from pathlib import Path

from .campaign import Campaign, CampaignError
from .ligands import LigandError, to_pdbqt

SCORE_LINE = re.compile(r"^\s*(\d+)\s+(-?\d+\.\d+)\s")


def find_vina(explicit: str | Path | None = None) -> Path:
    for candidate in (explicit, os.environ.get("VINA_BINARY"), "vina"):
        if not candidate:
            continue
        path = Path(candidate)
        if path.exists():
            return path
        from shutil import which
        found = which(str(candidate))
        if found:
            return Path(found)
    raise CampaignError(
        "AutoDock Vina not found. Run scripts/get_vina.sh, or set VINA_BINARY."
    )


def find_smina(explicit: str | Path | None = None) -> Path:
    """smina is a second engine, not a better one.

    It is here for one reason: it implements AutoDock4's scoring function
    without precomputed AutoGrid maps, and that function has an explicit
    Coulombic term and a desolvation term. Vina's and Vinardo's do not. Holding
    the engine constant and varying only the scoring function is how a
    comparison between them means anything, so smina also provides its own
    vina and vinardo implementations for the controls.
    """
    for candidate in (explicit, os.environ.get("SMINA_BINARY"), "smina", "smina.static"):
        if not candidate:
            continue
        path = Path(candidate)
        if path.exists():
            return path
        from shutil import which
        found = which(str(candidate))
        if found:
            return Path(found)
    raise CampaignError(
        "smina not found. Run scripts/get_smina.sh, or set SMINA_BINARY."
    )


# An entry in a campaign's `scoring_functions` list is either a bare scoring
# name, run by Vina, or "engine:scoring".
ENGINES = {"vina": find_vina, "smina": find_smina}


def resolve_scoring(entry: str) -> tuple[str, str]:
    engine, _, scoring = entry.partition(":")
    if not scoring:
        return "vina", engine
    if engine not in ENGINES:
        raise CampaignError(
            f"unknown docking engine {engine!r} in scoring function {entry!r}; "
            f"known engines: {', '.join(sorted(ENGINES))}"
        )
    return engine, scoring


def client_id() -> str:
    """Identifies the machine that produced a result. Not a secret and not a
    login: it exists so a bad client's results can be pulled out later."""
    return os.environ.get("DQ8_CLIENT_ID") or f"{socket.gethostname()}-{platform.machine()}"


def _parse_scores(stdout: str) -> list[float]:
    scores: list[float] = []
    for line in stdout.splitlines():
        m = SCORE_LINE.match(line)
        if m:
            scores.append(float(m.group(2)))
    return scores


def dock_one(campaign: Campaign, ident: str, smiles: str, *,
             vina: Path, receptor: Path, box: Path, out_dir: Path) -> dict:
    method = campaign.spec["method"]
    lig_pdbqt = out_dir / f"{ident}.pdbqt"

    started = time.time()
    try:
        prep = to_pdbqt(smiles, lig_pdbqt, seed=int(method["ligand_prep"]["seed"]))
    except LigandError as exc:
        return {
            "ligand_id": ident, "smiles": smiles, "status": "prep_failed",
            "error": str(exc), "best_affinity_kcal_per_mol": None,
        }

    cmd = [
        str(vina),
        "--receptor", str(receptor),
        "--ligand", str(lig_pdbqt),
        "--config", str(box),
        "--exhaustiveness", str(method["exhaustiveness"]),
        "--num_modes", str(method["num_modes"]),
        "--seed", str(method["seed"]),
        "--cpu", str(method.get("cpu_per_unit", 1)),
        "--out", str(out_dir / f"{ident}.docked.pdbqt"),
    ]
    proc = subprocess.run(cmd, capture_output=True, text=True)
    elapsed = time.time() - started

    if proc.returncode != 0:
        return {
            "ligand_id": ident, "smiles": smiles, "status": "dock_failed",
            "error": (proc.stderr or proc.stdout)[-500:],
            "best_affinity_kcal_per_mol": None, "seconds": round(elapsed, 2),
        }

    scores = _parse_scores(proc.stdout)
    if not scores:
        return {
            "ligand_id": ident, "smiles": smiles, "status": "no_poses",
            "best_affinity_kcal_per_mol": None, "seconds": round(elapsed, 2),
        }

    return {
        "ligand_id": ident,
        "smiles": smiles,
        "status": "ok",
        "best_affinity_kcal_per_mol": scores[0],
        "all_mode_affinities": scores,
        "seconds": round(elapsed, 2),
        **prep,
    }


def run_unit(campaign: Campaign, unit_index: int, *,
             vina_binary: str | Path | None = None) -> dict:
    registration = campaign.require_registered()
    units = campaign.work_units()
    if not 0 <= unit_index < len(units):
        raise CampaignError(f"unit {unit_index} out of range (0..{len(units) - 1})")

    work = campaign.work_dir
    receptor = work / "receptor.pdbqt"
    box = work / "receptor.box.txt"
    for path in (receptor, box):
        if not path.exists():
            raise CampaignError(f"{path.name} missing. Run `dq8screen prepare` first.")

    vina = find_vina(vina_binary)
    out_dir = work / "units" / f"{unit_index:05d}"
    out_dir.mkdir(parents=True, exist_ok=True)

    cid = client_id()
    started = datetime.now(timezone.utc).isoformat(timespec="seconds")
    results = [
        dock_one(campaign, ident, smiles, vina=vina, receptor=receptor,
                 box=box, out_dir=out_dir)
        for ident, smiles in units[unit_index]
    ]

    record = {
        "campaign_id": registration["campaign_id"],
        "unit": unit_index,
        "client_id": cid,
        "started_utc": started,
        "finished_utc": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "engine": f"autodock-vina {campaign.spec['method']['engine_version']}",
        "results": results,
    }
    # One file per (unit, client): append-only, so a replicate never clobbers
    # the first machine's answer.
    dest = work / "results" / f"unit-{unit_index:05d}.{cid}.json"
    dest.parent.mkdir(parents=True, exist_ok=True)
    dest.write_text(json.dumps(record, indent=2, sort_keys=True))
    return record
