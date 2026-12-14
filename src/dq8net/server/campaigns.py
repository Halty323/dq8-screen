"""Turning Track B's objective into work units.

The server prepares; the client computes. Everything a volunteer needs is a
content-addressed file and a payload inside a hash: the trimmed reference
complex, the published footprint, and a candidate structure. Nothing is
re-derived on the client, so nothing can drift there.

Two campaigns are built here.

  dq8net-cover-null    Random orientations of a real T cell receptor at the
                       real site. This is the calibration and soak workload:
                       it extends the published null distribution and it is
                       what the network runs when there is nothing else to do.
                       It is NOT a discovery campaign and nothing it produces
                       is a candidate for anything.

  dq8net-binder-score  Designed backbones from a GPU run, scored where they
                       were generated. This is the real workload; it has no
                       units until someone uploads designs.

Both inherit the thresholds published by dq8-cover-objective, pinned by that
campaign's id, exactly as the GPU pilot did.
"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np

from dq8screen import footprint as F
from dq8screen import structure as S

from .. import runners
from ..protocol import sha256_bytes
from .store import ServerError, Store

REPO = Path(__file__).resolve().parents[3]
FOOTPRINT_JSON = (REPO / "campaigns/dq8-tcr-footprint/published"
                  "/consensus_footprint.json")
THRESHOLDS_JSON = (REPO / "campaigns/dq8-cover-objective/published"
                   "/shortlist_thresholds.json")

# The reference frame every number in Track B is measured in. Same values as
# campaigns/dq8-cover-objective/campaign.yaml; a change here is a change of
# campaign, because it changes the hash of every payload.
REFERENCE = {
    "pdb_id": "1JK8",
    "alpha_chain": "A",
    "beta_chain": "B",
    "peptide_chain": "C",
    "groove_domains": {"alpha1": [1, 84], "beta1": [1, 95]},
}

# The known-answer control: T1D3 as crystallised on DQ8-insulin (6DFX, first
# copy), superposed into 1JK8's frame. cover-track.md records what it must
# score -- 878.7 A^2 and 0.9737 -- and two chain-mapping bugs were only ever
# caught by it.
CONTROL_INTERFACE = {
    "id": "6DFX-copy1", "pdb_id": "6DFX", "tcr": "T1D3",
    "alpha_chain": "A", "beta_chain": "B", "tcr_chains": ["G", "H"],
    "distinct_tcr": "T1D3",
}

METHOD = {
    "probe_radius_A": 1.4,
    "sasa_points_per_atom": 256,
    "clash_distance_A": 2.2,
    "touch_distance_A": 3.2,
    "max_attempts_per_pose": 40,
}


def _groove(ref_by: dict) -> list:
    g = REFERENCE["groove_domains"]
    return ([r for r in ref_by[REFERENCE["alpha_chain"]]
             if F._in_range(r.resid, *g["alpha1"])]
            + [r for r in ref_by[REFERENCE["beta_chain"]]
               if F._in_range(r.resid, *g["beta1"])]
            + list(ref_by[REFERENCE["peptide_chain"]]))


def thresholds() -> dict:
    """The pass criteria, read from the campaign that published them."""
    if not THRESHOLDS_JSON.is_file():
        raise ServerError(
            f"{THRESHOLDS_JSON} is missing. Run the dq8-cover-objective "
            "campaign before serving work against its thresholds.", 500)
    t = json.loads(THRESHOLDS_JSON.read_text())
    return {
        "coverage_A2": float(t["coverage_A2_min"]),
        "specificity": float(t["specificity_min"]),
        "max_clashes": int(t["hard_clashes_max"]),
        "source_campaign_id": t["campaign_id"],
    }


def prepare_inputs(store: Store, cache: Path) -> dict:
    """Fetch, trim, superpose, hash and store everything a client will need."""
    cache = Path(cache)
    cache.mkdir(parents=True, exist_ok=True)
    if not FOOTPRINT_JSON.is_file():
        raise ServerError(f"{FOOTPRINT_JSON} is missing; the footprint "
                          "campaign must be published first.", 500)
    fp_bytes = FOOTPRINT_JSON.read_bytes()
    fp_sha = store.put_input("footprint.json", fp_bytes, "application/json")

    ref_path = F.fetch(REFERENCE["pdb_id"], cache)
    ref_by = S.by_chain(S.parse_pdb(ref_path.read_text()))
    complex_res = _groove(ref_by)
    target_pdb = S.write_pdb(complex_res, remarks=[
        f"{REFERENCE['pdb_id']} chains "
        f"{REFERENCE['alpha_chain']}{REFERENCE['groove_domains']['alpha1']} "
        f"{REFERENCE['beta_chain']}{REFERENCE['groove_domains']['beta1']} "
        f"{REFERENCE['peptide_chain']}",
        "reference frame for all Track B coverage and specificity numbers"])
    target_sha = store.put_input("target.pdb", target_pdb.encode(),
                                 "chemical/x-pdb")

    placed = F.superpose_onto_reference(
        CONTROL_INTERFACE, F.fetch(CONTROL_INTERFACE["pdb_id"], cache),
        {"alpha1": ref_by[REFERENCE["alpha_chain"]],
         "beta1": ref_by[REFERENCE["beta_chain"]]},
        {k: tuple(v) for k, v in REFERENCE["groove_domains"].items()})
    control_pdb = S.write_pdb(placed["tcr_residues"], remarks=[
        f"{CONTROL_INTERFACE['tcr']} from {CONTROL_INTERFACE['pdb_id']} "
        f"chains {''.join(CONTROL_INTERFACE['tcr_chains'])}",
        f"superposed into {REFERENCE['pdb_id']} frame, CA RMSD "
        f"{placed['rmsd_A']:.3f} A"])
    control_sha = store.put_input("control-T1D3.pdb", control_pdb.encode(),
                                  "chemical/x-pdb")
    return {
        "footprint_sha256": fp_sha,
        "target_sha256": target_sha,
        "control_sha256": control_sha,
        "superposition_rmsd_A": round(placed["rmsd_A"], 3),
        "target_residues": len(complex_res),
        "control_residues": len(placed["tcr_residues"]),
    }


def _unit(prep: dict, items: list[dict], candidate_sha: str,
          candidate_name: str = "candidate.pdb") -> dict:
    return {
        "payload": {
            "target": "target.pdb",
            "target_sha256": prep["target_sha256"],
            "footprint": "footprint.json",
            "method": METHOD,
            "thresholds": thresholds(),
            "items": items,
        },
        "inputs": [
            {"name": "target.pdb", "sha256": prep["target_sha256"]},
            {"name": "footprint.json", "sha256": prep["footprint_sha256"]},
            {"name": candidate_name, "sha256": candidate_sha},
        ],
    }


def _resolve(store: Store, unit: dict) -> dict:
    """Run a unit on the server, to get the expected answer of a spike."""
    paths = {}
    tmp = Path(store.path).parent / "_spike"
    tmp.mkdir(parents=True, exist_ok=True)
    for i in unit["inputs"]:
        p = tmp / f"{i['sha256'][:12]}-{i['name']}"
        if not p.is_file():
            p.write_bytes(bytes(store.get_input(i["sha256"])["bytes"]))
        paths[i["name"]] = p
    return runners.run_unit("cover-score", unit["payload"], paths)


# ------------------------------------------------------------ the campaigns

def build_null_campaign(store: Store, cache: Path, *, poses: int = 2000,
                        poses_per_unit: int = 40, seed: int = 20261214,
                        spike_every: int = 20,
                        replication_fraction: float = 0.1) -> dict:
    """The calibration and soak campaign: random orientations of a real TCR."""
    prep = prepare_inputs(store, cache)
    th = thresholds()
    n_units = (poses + poses_per_unit - 1) // poses_per_unit
    definition = {
        "name": "dq8net-cover-null",
        "kind": "cover-score",
        "question": (
            "How does the coverage-and-specificity objective behave over a "
            "large sample of random orientations of a real T cell receptor at "
            "the real site? Calibration and network soak, not discovery."),
        "inherits": {
            "footprint_campaign_id": json.loads(
                FOOTPRINT_JSON.read_text()).get("campaign_id"),
            "thresholds_campaign_id": th["source_campaign_id"],
        },
        "reference": REFERENCE,
        "candidate": {**CONTROL_INTERFACE,
                      "superposition_rmsd_A": prep["superposition_rmsd_A"]},
        "method": METHOD,
        "thresholds": th,
        "null_model": {
            "description": (
                "Each unit rotates the receptor uniformly at random about its "
                "own centroid and slides it in along the complex-to-footprint "
                "normal until it just touches, which is the null published by "
                "dq8-cover-objective. Unit seeds are consecutive from the "
                "campaign seed, so any unit can be reproduced on its own."),
            "poses": poses, "poses_per_unit": poses_per_unit, "seed": seed,
        },
        "expectation": (
            "Registered before running: essentially no random pose clears the "
            "thresholds. The published 1,000-pose null had none, and a median "
            "pose reaching 5% of a real receptor's coverage. More than a "
            "handful passing is to be treated as a bug in the client or the "
            "scorer, not as a discovery."),
        "inputs": prep,
        "policy": {
            "credit_per_unit": 1.0,  # one credit per candidate scored
            "lease_seconds": 3600,
            "replication_fraction": replication_fraction,
            "quorum": 2,
            "spike_fraction": round(1.0 / spike_every, 4),
        },
        "publishing": {"license_code": "Apache-2.0",
                       "license_data": "CC-BY-4.0",
                       "publish_negatives": True,
                       "no_medical_claims": True},
    }
    reg = store.register_campaign(definition)
    if not reg["created"]:
        return {**reg, "note": "already registered; units unchanged"}

    rng = np.random.default_rng(seed)
    units: list[dict] = []
    pose_seed = seed
    for u in range(n_units):
        n = min(poses_per_unit, poses - u * poses_per_unit)
        items = []
        for k in range(n):
            pose_seed += 1
            items.append({"id": f"pose-{pose_seed}",
                          "candidate": "control-T1D3.pdb",
                          "pose": {"mode": "random-rotation",
                                   "seed": pose_seed}})
        unit = _unit(prep, items, prep["control_sha256"], "control-T1D3.pdb")
        unit["label"] = f"poses {u * poses_per_unit + 1}-{u * poses_per_unit + n}"
        # Sampled redundancy: a tenth of the units are answered twice and the
        # answers compared, which catches a broken client without halving the
        # throughput of the whole network.
        if rng.random() < replication_fraction:
            unit["replicas_wanted"] = 2
        units.append(unit)

    # Spiked known-answer units, indistinguishable from real work: the
    # crystallographic pose of the same receptor, whose answer is the number
    # cover-track.md records. The expected result is computed here, by the same
    # code the client will run, and never leaves the server.
    spikes = max(1, len(units) // spike_every)
    control_unit = _unit(prep, [{"id": "T1D3-crystallographic",
                                 "candidate": "control-T1D3.pdb",
                                 "pose": {"mode": "as-given"}}],
                         prep["control_sha256"], "control-T1D3.pdb")
    expected = _resolve(store, control_unit)
    positions = sorted(rng.choice(len(units) + spikes, size=spikes,
                                  replace=False).tolist())
    for offset, pos in enumerate(positions):
        spike = dict(control_unit)
        spike["label"] = "known-answer control (T1D3 crystallographic pose)"
        spike["spike"] = True
        spike["expected"] = expected
        units.insert(min(pos, len(units)), spike)

    out = store.add_units(reg["campaign_id"], units)
    return {**reg, **out, "spike_expected": {
        "coverage_A2": expected["max_coverage_A2"],
        "specificity": expected["max_specificity"]}}


def build_design_campaign(store: Store, cache: Path, *,
                          designs_per_unit: int = 8,
                          replication_fraction: float = 0.2) -> dict:
    """The real workload. Registered with no units; designs are added later."""
    prep = prepare_inputs(store, cache)
    th = thresholds()
    definition = {
        "name": "dq8net-binder-score",
        "kind": "cover-score",
        "question": (
            "Does a designed backbone cover the consensus T cell receptor "
            "footprint of HLA-DQ8-insulin as specifically as a real receptor "
            "does?"),
        "inherits": {
            "footprint_campaign_id": json.loads(
                FOOTPRINT_JSON.read_text()).get("campaign_id"),
            "thresholds_campaign_id": th["source_campaign_id"],
            "note": (
                "Same objective, same frame and same thresholds as the GPU "
                "pilot dq8-binder-pilot: coverage >= 867.7 A^2, specificity "
                ">= 0.973, zero clashes. Designs are scored in the pose they "
                "were generated in."),
        },
        "reference": REFERENCE,
        "method": METHOD,
        "thresholds": th,
        "batching": {"designs_per_unit": designs_per_unit},
        "expectation": (
            "The 10-backbone pilot passed 0 of 10: 8 cleared coverage, none "
            "cleared specificity. A pass rate much above the precedent's "
            "4 in 100 is to be treated as a suspected scoring bug until a "
            "forward fold says otherwise. No design scored here is a "
            "candidate for anything until it has been independently folded."),
        "inputs": prep,
        "policy": {
            "credit_per_unit": 1.0,  # one credit per design scored
            "lease_seconds": 3600,
            "replication_fraction": replication_fraction,
            "quorum": 2,
            "spike_fraction": 0.05,
        },
        "publishing": {"license_code": "Apache-2.0",
                       "license_data": "CC-BY-4.0",
                       "publish_negatives": True,
                       "no_medical_claims": True},
    }
    reg = store.register_campaign(definition)
    return {**reg, "designs_per_unit": designs_per_unit}


def add_designs(store: Store, campaign_id: str, design_paths: list[Path], *,
                designs_per_unit: int = 8) -> dict:
    """Upload designs from a GPU run and queue them for scoring."""
    camp = store.campaign(campaign_id)
    definition = json.loads(camp["definition"])
    prep = definition["inputs"]
    units: list[dict] = []
    batch: list[dict] = []
    batch_inputs: list[dict] = []
    for path in design_paths:
        data = Path(path).read_bytes()
        sha = sha256_bytes(data)
        name = f"design/{Path(path).name}"
        store.put_input(name, data, "chemical/x-pdb")
        batch.append({"id": Path(path).name, "candidate": name,
                      "pose": {"mode": "as-given"}})
        batch_inputs.append({"name": name, "sha256": sha})
        if len(batch) >= designs_per_unit:
            units.append(_batch_unit(prep, batch, batch_inputs))
            batch, batch_inputs = [], []
    if batch:
        units.append(_batch_unit(prep, batch, batch_inputs))
    return store.add_units(campaign_id, units)


def _batch_unit(prep: dict, items: list[dict], inputs: list[dict]) -> dict:
    return {
        "label": f"{len(items)} designs: {items[0]['id']}...{items[-1]['id']}",
        "payload": {
            "target": "target.pdb",
            "target_sha256": prep["target_sha256"],
            "footprint": "footprint.json",
            "method": METHOD,
            "thresholds": thresholds(),
            "items": items,
        },
        "inputs": [
            {"name": "target.pdb", "sha256": prep["target_sha256"]},
            {"name": "footprint.json", "sha256": prep["footprint_sha256"]},
            *inputs,
        ],
    }
