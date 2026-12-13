"""Verification: decide which returned results count.

Two checks, both from the architecture's trust layer:

  controls   ligands with a known reference score, docked on every client.
             A client that disagrees is broken or has been modified, and its
             results come out. Reference scores are written once, by the first
             trusted run, and never edited.

  replicates the same unit run on a second machine. Agreement within tolerance
             is the evidence that a score is reproducible at all.

Neither check protects the shortlist on its own. The shortlist is re-docked
centrally before anything is ordered.
"""

from __future__ import annotations

import json
from pathlib import Path

from .campaign import Campaign, CampaignError
from .dock import client_id, dock_one, find_vina


def controls_lock_path(campaign: Campaign) -> Path:
    return campaign.published_dir / "controls.lock.json"


def _dock_controls(campaign: Campaign, vina_binary=None) -> dict[str, float]:
    names = campaign.spec["verification"]["controls"]
    library = dict(campaign.ligands())
    missing = [n for n in names if n not in library]
    if missing:
        raise CampaignError(f"control ligands not in the library: {missing}")

    work = campaign.work_dir
    vina = find_vina(vina_binary)
    out_dir = work / "controls"
    out_dir.mkdir(parents=True, exist_ok=True)

    scores: dict[str, float] = {}
    for name in names:
        res = dock_one(campaign, name, library[name], vina=vina,
                       receptor=work / "receptor.pdbqt",
                       box=work / "receptor.box.txt", out_dir=out_dir)
        if res["status"] != "ok":
            raise CampaignError(f"control {name} failed to dock: {res.get('error')}")
        scores[name] = res["best_affinity_kcal_per_mol"]
    return scores


def lock_controls(campaign: Campaign, *, vina_binary=None, force: bool = False) -> dict:
    """Record reference scores for the control ligands. Run once, on a machine
    you trust, before opening the campaign to volunteers."""
    path = controls_lock_path(campaign)
    if path.exists() and not force:
        return json.loads(path.read_text())
    record = {
        "campaign_id": campaign.require_registered()["campaign_id"],
        "locked_by_client": client_id(),
        "tolerance_kcal_per_mol": campaign.spec["verification"]["score_tolerance"],
        "reference_scores": _dock_controls(campaign, vina_binary),
    }
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(record, indent=2, sort_keys=True))
    return record


def check_client(campaign: Campaign, *, vina_binary=None) -> dict:
    """Re-dock the controls here and compare with the locked references."""
    path = controls_lock_path(campaign)
    if not path.exists():
        raise CampaignError("controls are not locked. Run `dq8screen lock-controls`.")
    lock = json.loads(path.read_text())
    tol = float(lock["tolerance_kcal_per_mol"])
    observed = _dock_controls(campaign, vina_binary)

    deviations = {
        name: round(observed[name] - ref, 3)
        for name, ref in lock["reference_scores"].items()
    }
    failures = {n: d for n, d in deviations.items() if abs(d) > tol}
    return {
        "client_id": client_id(),
        "tolerance_kcal_per_mol": tol,
        "reference_scores": lock["reference_scores"],
        "observed_scores": observed,
        "deviations": deviations,
        "passed": not failures,
        "failures": failures,
    }


def replicate_agreement(campaign: Campaign) -> dict:
    """Compare results for units that more than one client returned."""
    tol = float(campaign.spec["verification"]["score_tolerance"])
    by_unit: dict[int, dict[str, dict[str, float]]] = {}

    for path in sorted((campaign.work_dir / "results").glob("unit-*.json")):
        rec = json.loads(path.read_text())
        scores = {
            r["ligand_id"]: r["best_affinity_kcal_per_mol"]
            for r in rec["results"] if r["status"] == "ok"
        }
        by_unit.setdefault(rec["unit"], {})[rec["client_id"]] = scores

    replicated = {u: c for u, c in by_unit.items() if len(c) > 1}
    disagreements = []
    for unit, clients in replicated.items():
        names = sorted(clients)
        base = clients[names[0]]
        for other in names[1:]:
            for ligand, score in clients[other].items():
                if ligand in base and abs(score - base[ligand]) > tol:
                    disagreements.append({
                        "unit": unit, "ligand_id": ligand,
                        "clients": [names[0], other],
                        "scores": [base[ligand], score],
                        "difference": round(score - base[ligand], 3),
                    })
    return {
        "units_total": len(by_unit),
        "units_replicated": len(replicated),
        "replicate_fraction": round(len(replicated) / len(by_unit), 3) if by_unit else 0.0,
        "target_fraction": campaign.spec["verification"]["replicate_fraction"],
        "tolerance_kcal_per_mol": tol,
        "disagreements": disagreements,
        "passed": not disagreements,
    }
