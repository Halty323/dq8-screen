"""Retrospective validation: is a screen worth running at all?

Docks a small labelled test set into each candidate pocket and asks whether the
one compound with measured DQ8 binding outranks close analogues that were
tested and found inactive. Also checks, structurally, whether the best pose
makes the hydrogen bonds a published model predicts.

This produces no candidates and no shortlist. It decides whether the screening
method discriminates, which the pilot showed could not be assumed.
"""

from __future__ import annotations

import hashlib
import json
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import yaml

from .campaign import CampaignError, _canonical
from .dock import find_vina
from .ligands import to_pdbqt
from .receptor import fetch_structure, sha256, split_receptor

BACKBONE = {"N", "CA", "C", "O", "OXT"}


# --------------------------------------------------------------- structure
def parse_residues(pdb: Path) -> dict[tuple[str, int], dict]:
    res: dict[tuple[str, int], dict] = {}
    for line in pdb.read_text().splitlines():
        if not line.startswith("ATOM"):
            continue
        key = (line[21], int(line[22:26]))
        entry = res.setdefault(key, {"name": line[17:20].strip(), "atoms": {}})
        entry["atoms"][line[12:16].strip()] = np.array(
            [float(line[30:38]), float(line[38:46]), float(line[46:54])]
        )
    return res


def sidechain_centroid(res: dict, key: tuple[str, int]) -> np.ndarray:
    if key not in res:
        raise CampaignError(f"residue {key[0]}:{key[1]} not in the structure")
    atoms = {k: v for k, v in res[key]["atoms"].items() if k not in BACKBONE}
    if not atoms:                                   # glycine
        atoms = res[key]["atoms"]
    return np.array(list(atoms.values())).mean(axis=0)


def pocket_centres(res: dict, spec: dict) -> dict[str, np.ndarray]:
    chain = spec["target"]["peptide_chain"]
    register = spec["target"]["core_register"]
    return {
        pocket: sidechain_centroid(res, (chain, int(register[pocket])))
        for pocket in spec["pockets"]
    }


def corroborate_register(res: dict, spec: dict,
                         centres: dict[str, np.ndarray]) -> dict:
    """Check the register against an independent published observation."""
    rule = spec["register_corroboration"]
    points = []
    for token in rule["residues"]:
        chain, num = token.split(":")
        points.append(sidechain_centroid(res, (chain, int(num))))
    midpoint = np.mean(points, axis=0)

    distances = {p: float(np.linalg.norm(c - midpoint)) for p, c in centres.items()}
    nearest = min(distances, key=distances.get)
    expected = rule["expected_pocket"]
    limit = float(rule["max_distance_A"])

    if nearest != expected or distances[expected] > limit:
        raise CampaignError(
            f"register corroboration failed: the midpoint of "
            f"{rule['residues']} is nearest {nearest} "
            f"({distances[nearest]:.1f} A) but the definition expects {expected} "
            f"({distances[expected]:.1f} A, limit {limit} A). The core register "
            "is probably wrong; fix it before docking anything."
        )
    return {
        "residues": rule["residues"],
        "midpoint": midpoint.round(3).tolist(),
        "distance_to_each_pocket_A": {p: round(d, 2) for p, d in distances.items()},
        "nearest_pocket": nearest,
        "expected_pocket": expected,
        "passed": True,
        "source": rule["source"],
    }


def write_box(path: Path, centre: np.ndarray, size: list[float]) -> Path:
    path.write_text(
        f"center_x = {centre[0]:.3f}\ncenter_y = {centre[1]:.3f}\n"
        f"center_z = {centre[2]:.3f}\nsize_x = {size[0]:.3f}\n"
        f"size_y = {size[1]:.3f}\nsize_z = {size[2]:.3f}\n"
    )
    return path


# ------------------------------------------------------------- pose check
def _pose_atoms(pdbqt: Path) -> list[tuple[str, np.ndarray]]:
    """First model only: AutoDock type and coordinates."""
    atoms: list[tuple[str, np.ndarray]] = []
    for line in pdbqt.read_text().splitlines():
        if line.startswith("ENDMDL"):
            break
        if line.startswith(("ATOM", "HETATM")):
            atoms.append((
                line[77:79].strip(),
                np.array([float(line[30:38]), float(line[38:46]), float(line[46:54])]),
            ))
    return atoms


def check_pose_contacts(pose: Path, res: dict, rules: list[dict]) -> list[dict]:
    """Shortest distance from any polar ligand atom to the named receptor atoms.

    Deliberately generous: it asks whether the pose is anywhere near making the
    published hydrogen bonds, not whether the geometry is ideal.
    """
    polar = [xyz for kind, xyz in _pose_atoms(pose) if kind in {"OA", "O", "N", "NA", "OS"}]
    out: list[dict] = []
    for rule in rules:
        chain, num = rule["residue"].split(":")
        key = (chain, int(num))
        if key not in res:
            out.append({**rule, "observed_distance_A": None, "satisfied": False,
                        "note": "residue absent"})
            continue
        targets = [res[key]["atoms"][a] for a in rule["atoms"] if a in res[key]["atoms"]]
        if not targets or not polar:
            out.append({**rule, "observed_distance_A": None, "satisfied": False,
                        "note": "no comparable atoms"})
            continue
        d = min(float(np.linalg.norm(p - t)) for p in polar for t in targets)
        out.append({
            "residue": rule["residue"], "residue_name": rule["residue_name"],
            "atoms": rule["atoms"], "max_distance_A": rule["max_distance_A"],
            "observed_distance_A": round(d, 2),
            "satisfied": d <= float(rule["max_distance_A"]),
        })
    return out


# ------------------------------------------------------------------ metrics
def evaluate(rows: list[dict], spec: dict) -> dict:
    """Per-pocket verdict against the pre-declared criteria."""
    crit = spec["pass_criteria"]
    key = spec["scores"]["primary"]
    scored = [r for r in rows if r.get(key) is not None]
    scored.sort(key=lambda r: r[key])                 # more negative is better

    actives = [r for r in scored if r["label"] == "active"]
    inactives = [r for r in scored if r["label"] == "inactive"]
    decoys = [r for r in scored if r["label"] == "decoy"]

    if not actives:
        return {"passed": False, "reason": "no active docked successfully"}
    active = actives[0]

    beaten = {r["id"]: round(r[key] - active[key], 3) for r in inactives}
    beats_all = all(v > 0 for v in beaten.values())

    better_decoys = sum(1 for r in decoys if r[key] < active[key])
    decoy_fraction = better_decoys / len(decoys) if decoys else 0.0
    limit = float(crit["active_in_top_fraction_of_decoys"])
    top_fraction_ok = decoy_fraction <= limit

    return {
        "active": active["id"],
        "active_score": active[key],
        "active_rank_overall": scored.index(active) + 1,
        "n_scored": len(scored),
        "labelled_inactives": beaten,
        "active_beats_all_labelled_inactives": beats_all,
        "decoys_scoring_better_than_active": better_decoys,
        "decoys_total": len(decoys),
        "decoy_fraction_above_active": round(decoy_fraction, 3),
        "decoy_fraction_limit": limit,
        "active_in_top_fraction_of_decoys": top_fraction_ok,
        "passed": bool(beats_all and top_fraction_ok),
    }


# --------------------------------------------------------------------- run
def run(root: str | Path, *, vina_binary=None) -> dict:
    root = Path(root)
    spec_path = root / "validation.yaml"
    if not spec_path.exists():
        raise CampaignError(f"no validation.yaml in {root}")
    spec = yaml.safe_load(spec_path.read_text())
    digest = hashlib.sha256(_canonical(spec).encode()).hexdigest()

    work = root / "_work"
    work.mkdir(parents=True, exist_ok=True)
    published = root / "published"
    published.mkdir(parents=True, exist_ok=True)

    # Freeze the definition before anything runs.
    reg_path = published / "validation.registered.json"
    if reg_path.exists():
        prior = json.loads(reg_path.read_text())
        if prior["definition_sha256"] != digest:
            raise CampaignError(
                "validation.yaml changed after registration. Copy the directory "
                "and register the change as a new validation."
            )
    else:
        reg_path.write_text(json.dumps(
            {"validation_id": f"{spec['name']}-{digest[:12]}",
             "definition_sha256": digest, "definition": spec},
            indent=2, sort_keys=True))

    # Structure, receptor, pockets.
    pdb = fetch_structure(spec["target"]["pdb_id"], work / f"{spec['target']['pdb_id']}.pdb")
    res = parse_residues(pdb)
    centres = pocket_centres(res, spec)
    corroboration = corroborate_register(res, spec, centres)

    receptor_pdbqt = work / "receptor.pdbqt"
    if not receptor_pdbqt.exists():
        import subprocess
        receptor_pdb = split_receptor(pdb, _ShimCampaign(spec), work / "receptor.pdb")
        any_centre = next(iter(centres.values()))
        subprocess.run([
            "mk_prepare_receptor.py", "--read_pdb", str(receptor_pdb),
            "-o", str(work / "receptor"), "-p", "-a", "--default_altloc", "A",
            "--box_center", *[str(v) for v in any_centre],
            "--box_size", *[str(v) for v in spec["box_size"]],
        ], capture_output=True, text=True)
        if not receptor_pdbqt.exists():
            raise CampaignError("receptor preparation failed")

    vina = find_vina(vina_binary)
    import subprocess

    # One scoring function by default, so an older definition reproduces
    # exactly. Listing more turns this into a scoring-function comparison.
    scoring_functions = spec.get("scoring_functions", ["vina"])

    results: dict[str, list[dict]] = {}
    poses: dict[str, Path] = {}
    for pocket, centre in centres.items():
      box = write_box(work / f"box_{pocket}.txt", centre, spec["box_size"])
      for scoring in scoring_functions:
        group = pocket if len(scoring_functions) == 1 else f"{pocket}/{scoring}"
        out_dir = work / group.replace("/", "_")
        out_dir.mkdir(parents=True, exist_ok=True)
        rows: list[dict] = []
        for entry in spec["test_set"]:
            ident, smiles = entry["id"], entry["smiles"]
            lig = out_dir / f"{ident}.pdbqt"
            try:
                prep = to_pdbqt(smiles, lig, seed=int(spec["method"]["ligand_prep"]["seed"]))
            except Exception as exc:                       # noqa: BLE001
                rows.append({**entry, "status": "prep_failed", "error": str(exc),
                             "best_affinity_kcal_per_mol": None})
                continue
            docked = out_dir / f"{ident}.docked.pdbqt"
            proc = subprocess.run([
                str(vina), "--receptor", str(receptor_pdbqt), "--ligand", str(lig),
                "--config", str(box), "--scoring", scoring,
                "--exhaustiveness", str(spec["method"]["exhaustiveness"]),
                "--num_modes", str(spec["method"]["num_modes"]),
                "--seed", str(spec["method"]["seed"]), "--cpu", "1",
                "--out", str(docked),
            ], capture_output=True, text=True)
            from .dock import _parse_scores
            scores = _parse_scores(proc.stdout)
            if proc.returncode != 0 or not scores:
                rows.append({**entry, "status": "dock_failed",
                             "best_affinity_kcal_per_mol": None})
                continue
            heavy = prep["heavy_atoms"]
            rows.append({
                **entry, "pocket": pocket, "scoring": scoring, "status": "ok",
                "best_affinity_kcal_per_mol": scores[0],
                "heavy_atoms": heavy,
                "ligand_efficiency": round(-scores[0] / heavy, 4) if heavy else None,
            })
            if (ident == spec["pose_check"]["ligand"]
                    and pocket == spec["pose_check"]["pocket"]
                    and scoring == scoring_functions[0]):
                poses[pocket] = docked
        results[group] = rows

    verdicts = {p: evaluate(rows, spec) for p, rows in results.items()}

    pose_rule = spec["pose_check"]
    pose_result = None
    if pose_rule["pocket"] in poses:
        contacts = check_pose_contacts(poses[pose_rule["pocket"]], res,
                                       pose_rule["contacts"])
        pose_result = {
            "ligand": pose_rule["ligand"], "pocket": pose_rule["pocket"],
            "source": pose_rule["source"], "contacts": contacts,
            "all_satisfied": all(c["satisfied"] for c in contacts),
        }

    passing = [p for p, v in verdicts.items() if v.get("passed")]
    manifest = {
        "validation_id": f"{spec['name']}-{digest[:12]}",
        "definition_sha256": digest,
        "run_utc": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "structure_sha256": sha256(pdb),
        "pocket_centres": {p: c.round(3).tolist() for p, c in centres.items()},
        "scoring_functions": scoring_functions,
        "register_corroboration": corroboration,
        "verdicts": verdicts,
        "pockets_passing": passing,
        "pose_check": pose_result,
        "recommendation": _recommend(passing, verdicts, spec),
        "caveat": (
            "One compound with measured binding and three measured inactives "
            "cannot establish enrichment. This is a falsification test: a "
            "pocket that fails here is not worth screening, but passing does "
            "not prove the method works."
        ),
    }
    (published / "validation.manifest.json").write_text(
        json.dumps(manifest, indent=2, sort_keys=True))
    _write_rows_csv(published / "validation.results.csv", results)
    return manifest


def _recommend(passing: list[str], verdicts: dict, spec: dict) -> str:
    if not passing:
        return ("No pocket separates the active from its measured inactives. "
                "Do not run a large screen with this scoring function; change "
                "the method, not the library.")
    if len(passing) == 1:
        return (f"Screen {passing[0]} only. Every other pocket failed the "
                "pre-declared criteria.")
    return (f"Pockets {', '.join(passing)} pass. Prefer the one the published "
            "model supports, and treat the rest as secondary.")


def _write_rows_csv(path: Path, results: dict[str, list[dict]]) -> None:
    import csv
    fields = ["pocket", "scoring", "id", "label", "status",
              "best_affinity_kcal_per_mol", "heavy_atoms", "ligand_efficiency",
              "evidence"]
    with path.open("w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=fields, extrasaction="ignore")
        w.writeheader()
        for group, rows in results.items():
            for r in sorted(rows, key=lambda r: (
                    r.get("best_affinity_kcal_per_mol") is None,
                    r.get("best_affinity_kcal_per_mol") or 0)):
                w.writerow({**r, "pocket": r.get("pocket", group)})


class _ShimCampaign:
    """split_receptor only needs the chain list."""
    def __init__(self, spec: dict):
        self.spec = {"target": {"receptor_chains": spec["target"]["receptor_chains"]}}
