"""What a work unit actually computes.

This module is the only place in dq8net that touches science, and it does no
science of its own: it unpacks a payload, checks it, and calls dq8screen, which
is the same code the published campaigns ran. A volunteer therefore reproduces
a published number bit for bit rather than running a client-specific
reimplementation of it.

dq8screen.structure and dq8screen.footprint import nothing but numpy, pyyaml
and the standard library, so a volunteer needs no rdkit, no licensed software
and no GPU to run this.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import numpy as np

from dq8screen import footprint as F
from dq8screen import structure as S

from .protocol import UNIT_KINDS, ProtocolError


class RunnerError(RuntimeError):
    pass


# Caches keyed by the content hash of the target, so a client that scores a
# thousand candidates against one target pays for the free-surface calculation
# once. The hash is the key, so a changed target can never hit a stale cache.
_TARGET_CACHE: dict[tuple, Any] = {}


def _need(payload: dict, key: str):
    if key not in payload:
        raise ProtocolError(f"payload is missing '{key}'")
    return payload[key]


def _input(inputs: dict[str, Path], name: str) -> Path:
    if name not in inputs:
        raise ProtocolError(f"unit refers to input {name!r}, which it did not "
                            "declare")
    return inputs[name]


def _prepared_target(target_path: Path, footprint_path: Path, probe: float,
                     n_points: int, key: str):
    """The reference complex, its footprint indices and its free surface."""
    cached = _TARGET_CACHE.get((key, probe, n_points))
    if cached is not None:
        return cached
    complex_res = S.read_structure(target_path)
    fp = json.loads(Path(footprint_path).read_text())
    want = set(fp["residues"])
    labels = [f"{r.chain}/{r.resid}/{r.name}" for r in complex_res]
    idx = [i for i, lab in enumerate(labels) if lab in want]
    missing = want - {labels[i] for i in idx}
    if missing:
        raise RunnerError(
            f"{len(missing)} footprint residues are absent from the target "
            f"structure, e.g. {sorted(missing)[:3]}. The target and the "
            "footprint must be in the same frame.")
    free = S.residue_sasa(complex_res, probe=probe, n_points=n_points)
    coords, _, _ = S.atom_table(complex_res)
    out = {
        "complex": complex_res,
        "footprint_idx": idx,
        "free": free,
        "coords": coords,
        "centroid": coords.mean(axis=0),
        "footprint_centroid": np.concatenate(
            [complex_res[i].coords for i in idx]).mean(axis=0),
        "footprint_campaign_id": fp.get("campaign_id"),
        "footprint_free_A2": float(free[np.array(sorted(idx))].sum()),
    }
    _TARGET_CACHE[(key, probe, n_points)] = out
    return out


def run_cover_score(payload: dict, inputs: dict[str, Path],
                    progress=None) -> dict:
    """Score candidates against a published footprint.

    payload:
      target, footprint    input names, the reference complex and its footprint
      method               probe_radius_A, sasa_points_per_atom,
                           clash_distance_A, touch_distance_A
      thresholds           coverage_A2, specificity, max_clashes -- the
                           campaign's pre-registered pass criteria, carried in
                           the payload so they are inside the payload hash
      items                what to score; each is
                           {id, candidate, pose: {...}}
                             pose {"mode": "as-given"}        score where it is
                             pose {"mode": "random-rotation", "seed": n}
                                  rotate about its own centre and slide in
                                  along the surface normal until it touches
    """
    method = payload.get("method") or {}
    probe = float(method.get("probe_radius_A", 1.4))
    n_points = int(method.get("sasa_points_per_atom", 256))
    clash = float(method.get("clash_distance_A", 2.2))
    touch = float(method.get("touch_distance_A", 3.2))
    max_attempts = int(method.get("max_attempts_per_pose", 40))

    target_name = str(_need(payload, "target"))
    fp_name = str(_need(payload, "footprint"))
    target_path = _input(inputs, target_name)
    prep = _prepared_target(
        target_path, _input(inputs, fp_name), probe, n_points,
        key=payload.get("target_sha256") or str(target_path))

    th = payload.get("thresholds") or {}
    min_cov = float(th.get("coverage_A2", float("inf")))
    min_spec = float(th.get("specificity", float("inf")))
    max_clashes = int(th.get("max_clashes", 0))

    items = list(_need(payload, "items"))
    if not items:
        raise ProtocolError("a cover-score unit with no items")
    scored: list[dict] = []
    for n, item in enumerate(items):
        cand_path = _input(inputs, str(_need(item, "candidate")))
        candidate = S.read_structure(cand_path)
        pose = item.get("pose") or {"mode": "as-given"}
        mode = pose.get("mode", "as-given")
        attempts = 0
        if mode == "as-given":
            placed = candidate
        elif mode == "random-rotation":
            rng = np.random.default_rng(int(_need(pose, "seed")))
            placed = None
            for attempts in range(1, max_attempts + 1):
                placed = F.place_random_pose(
                    candidate, prep["coords"], prep["footprint_centroid"],
                    prep["centroid"], rng, touch=touch)
                if placed is not None:
                    break
            if placed is None:
                raise RunnerError(
                    f"item {item.get('id')}: no pose could be seated in "
                    f"{max_attempts} attempts")
        else:
            raise ProtocolError(f"unknown pose mode {mode!r}")

        sc = F.score_pose(prep["complex"], prep["footprint_idx"], placed,
                          probe=probe, n_points=n_points,
                          clash_distance=clash, free=prep["free"])
        sc["id"] = str(item.get("id", n))
        sc["pose_mode"] = mode
        if mode == "random-rotation":
            sc["pose_seed"] = int(pose["seed"])
            sc["pose_attempts"] = attempts
        sc["passes"] = bool(sc["coverage_A2"] >= min_cov
                            and sc["specificity"] >= min_spec
                            and sc["hard_clashes"] <= max_clashes)
        scored.append(sc)
        if progress is not None:
            progress(n + 1, len(items), sc)

    cov = [s["coverage_A2"] for s in scored]
    spec = [s["specificity"] for s in scored]
    return {
        "kind": "cover-score",
        "kind_version": UNIT_KINDS["cover-score"],
        "n_items": len(scored),
        "sum_coverage_A2": round(float(sum(cov)), 3),
        "max_coverage_A2": round(float(max(cov)), 3),
        "sum_total_buried_A2": round(
            float(sum(s["total_buried_A2"] for s in scored)), 3),
        "mean_specificity": round(float(sum(spec) / len(spec)), 6),
        "max_specificity": round(float(max(spec)), 6),
        "sum_hard_clashes": int(sum(s["hard_clashes"] for s in scored)),
        "passing": int(sum(1 for s in scored if s["passes"])),
        "footprint_campaign_id": prep["footprint_campaign_id"],
        "footprint_free_A2": round(prep["footprint_free_A2"], 1),
        "items": scored,
    }


RUNNERS = {"cover-score": run_cover_score}


def run_unit(kind: str, payload: dict, inputs: dict[str, Path],
             progress=None) -> dict:
    if kind not in RUNNERS:
        raise ProtocolError(
            f"this client cannot run unit kind {kind!r}; it knows "
            f"{sorted(RUNNERS)}. Upgrade the client rather than guessing.")
    return RUNNERS[kind](payload, inputs, progress=progress)
