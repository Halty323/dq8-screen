"""Publishing: the live record is the public record.

There is no private store that gets exported. Results are written straight into
the form anyone can download, including the compounds that scored badly, which
are half the value to the next person.
"""

from __future__ import annotations

import json
from datetime import datetime, timezone
from pathlib import Path

import pyarrow as pa
import pyarrow.parquet as pq

from .campaign import Campaign, CampaignError
from . import verify


def collect(campaign: Campaign) -> list[dict]:
    """Every returned result, one row per (unit, client, ligand)."""
    rows: list[dict] = []
    results_dir = campaign.work_dir / "results"
    if not results_dir.exists():
        return rows
    for path in sorted(results_dir.glob("unit-*.json")):
        rec = json.loads(path.read_text())
        for r in rec["results"]:
            rows.append({
                "campaign_id": rec["campaign_id"],
                "unit": rec["unit"],
                "client_id": rec["client_id"],
                "engine": rec["engine"],
                "finished_utc": rec["finished_utc"],
                "ligand_id": r["ligand_id"],
                "smiles": r["smiles"],
                "canonical_smiles": r.get("canonical_smiles"),
                "status": r["status"],
                "best_affinity_kcal_per_mol": r.get("best_affinity_kcal_per_mol"),
                "heavy_atoms": r.get("heavy_atoms"),
                "rotatable_bonds": r.get("rotatable_bonds"),
                "forcefield": r.get("forcefield"),
                "seconds": r.get("seconds"),
                "error": r.get("error"),
            })
    return rows


def _consensus(rows: list[dict]) -> list[dict]:
    """One row per ligand. Where clients replicated a unit, keep the mean and
    the spread rather than silently picking one."""
    by_ligand: dict[str, list[dict]] = {}
    for row in rows:
        by_ligand.setdefault(row["ligand_id"], []).append(row)

    out: list[dict] = []
    for ligand, group in by_ligand.items():
        ok = [g for g in group if g["status"] == "ok"]
        if not ok:
            out.append({
                "ligand_id": ligand, "smiles": group[0]["smiles"],
                "canonical_smiles": group[0]["canonical_smiles"],
                "status": group[0]["status"], "n_results": len(group),
                "best_affinity_kcal_per_mol": None, "spread_kcal_per_mol": None,
                "heavy_atoms": group[0]["heavy_atoms"],
                "ligand_efficiency": None,
            })
            continue
        scores = [g["best_affinity_kcal_per_mol"] for g in ok]
        mean = sum(scores) / len(scores)
        heavy = ok[0]["heavy_atoms"]
        out.append({
            "ligand_id": ligand,
            "smiles": ok[0]["smiles"],
            "canonical_smiles": ok[0]["canonical_smiles"],
            "status": "ok",
            "n_results": len(ok),
            "best_affinity_kcal_per_mol": round(mean, 3),
            "spread_kcal_per_mol": round(max(scores) - min(scores), 3),
            "heavy_atoms": heavy,
            # Score per heavy atom. Without it a screen just ranks by size.
            "ligand_efficiency": round(-mean / heavy, 4) if heavy else None,
        })
    return out


def shortlist(campaign: Campaign, consensus: list[dict]) -> list[dict]:
    rule = campaign.spec["shortlist"]
    key = rule["rank_by"]
    scored = [c for c in consensus if c.get(key) is not None]
    reverse = rule["direction"] == "descending"
    scored.sort(key=lambda c: c[key], reverse=reverse)
    cutoff = float(rule["cutoff"])
    if reverse:
        passing = [c for c in scored if c[key] >= cutoff]
    else:
        passing = [c for c in scored if c[key] <= cutoff]
    return passing[: int(rule["max_size"])]


def publish(campaign: Campaign) -> dict:
    registration = campaign.require_registered()
    rows = collect(campaign)
    if not rows:
        raise CampaignError("no results to publish. Run some units first.")

    out = campaign.published_dir
    out.mkdir(parents=True, exist_ok=True)

    # Every result, negatives included.
    table = pa.Table.from_pylist(rows)
    pq.write_table(table, out / "results.parquet")
    _write_csv(out / "results.csv", rows)

    consensus = _consensus(rows)
    consensus.sort(key=lambda c: (c["best_affinity_kcal_per_mol"] is None,
                                  c["best_affinity_kcal_per_mol"]))
    _write_csv(out / "consensus.csv", consensus)

    picks = shortlist(campaign, consensus)
    (out / "shortlist.json").write_text(json.dumps(picks, indent=2))

    try:
        replicates = verify.replicate_agreement(campaign)
    except CampaignError:
        replicates = None

    manifest = {
        "campaign_id": registration["campaign_id"],
        "definition_sha256": registration["definition_sha256"],
        "published_utc": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "counts": {
            "raw_results": len(rows),
            "ligands": len(consensus),
            "docked_ok": sum(1 for c in consensus if c["status"] == "ok"),
            "failed": sum(1 for c in consensus if c["status"] != "ok"),
            "shortlisted": len(picks),
        },
        "shortlist_rule": campaign.spec["shortlist"],
        "replicate_check": replicates,
        "receptor": json.loads((campaign.work_dir / "receptor.json").read_text())
        if (campaign.work_dir / "receptor.json").exists() else None,
        "licenses": campaign.spec["publishing"],
        "files": {
            "campaign.registered.json": "the pre-registered definition",
            "results.parquet": "every result from every client, negatives included",
            "results.csv": "same rows as text",
            "consensus.csv": "one row per ligand, mean across replicates",
            "shortlist.json": "candidates passing the pre-declared cutoff",
            "controls.lock.json": "reference scores for the control ligands",
        },
        "caveat": (
            "Docking scores rank candidates; they do not measure binding. "
            "Nothing here has been tested in a laboratory. The shortlist is "
            "re-docked centrally before any compound is ordered."
        ),
    }
    (out / "manifest.json").write_text(json.dumps(manifest, indent=2, sort_keys=True))
    return manifest


def _write_csv(path: Path, rows: list[dict]) -> None:
    import csv
    if not rows:
        return
    keys = list(rows[0].keys())
    with path.open("w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=keys)
        w.writeheader()
        for r in rows:
            w.writerow(r)
