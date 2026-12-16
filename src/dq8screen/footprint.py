"""Track B, campaign 1: the surface a T cell reads on DQ8-insulin.

Read campaigns/dq8-tcr-footprint/campaign.yaml first; it is the pre-registration
and it explains why this exists. In short: Track B wants to design a protein
that covers the part of the HLA-DQ8 / insulin-peptide complex an autoreactive T
cell receptor binds, and before designing anything it is worth knowing whether
the receptors that cause the disease share one patch of surface at all.

The output is two things:

  1. A verdict on that question, against criteria fixed by hash beforehand.
  2. The consensus footprint, in the reference structure's own numbering, plus
     the occlusion metric and the value a real T cell receptor scores on it.
     That is Track B's objective function: fraction of the footprint's free
     solvent-accessible area that a candidate buries. It needs no GPU, no
     learned model and no licence, so a volunteer client can verify it, and
     there is no aggregate label for a bulk property to hide behind.
"""

from __future__ import annotations

import hashlib
import json
import urllib.request
from pathlib import Path

import numpy as np
import yaml

from . import structure as S
from .structure import Residue, StructureError

RCSB = "https://files.rcsb.org/download/{}.pdb"


class FootprintError(RuntimeError):
    pass


def _canonical(obj) -> str:
    return json.dumps(obj, sort_keys=True, separators=(",", ":"), default=str)


# ------------------------------------------------------------------ fetching

def fetch(pdb_id: str, cache: Path) -> Path:
    cache.mkdir(parents=True, exist_ok=True)
    path = cache / f"{pdb_id.upper()}.pdb"
    if path.exists() and path.stat().st_size > 1000:
        return path
    url = RCSB.format(pdb_id.upper())
    with urllib.request.urlopen(url, timeout=120) as r:  # noqa: S310
        data = r.read()
    if b"ATOM" not in data[:200000]:
        raise FootprintError(f"{url} did not return a structure")
    path.write_bytes(data)
    return path


# -------------------------------------------------------------- numbering

def _resseq(resid: str) -> int:
    """Leading integer of a residue id, ignoring any insertion code."""
    i = 0
    if resid.startswith("-"):
        i = 1
    while i < len(resid) and resid[i].isdigit():
        i += 1
    if i == 0 or (i == 1 and resid.startswith("-")):
        raise FootprintError(f"cannot read a residue number from {resid!r}")
    return int(resid[:i])


def _in_range(resid: str, lo: int, hi: int) -> bool:
    return lo <= _resseq(resid) <= hi


# --------------------------------------------------------- superposition

def _groove_pairs(mobile: list[Residue], ref: list[Residue],
                  lo: int, hi: int) -> list[tuple[int, int]]:
    """Index pairs (mobile, ref) for identical aligned residues in the groove
    domain that both have a CA."""
    pairs = S.matched_pairs(S.sequence(mobile), S.sequence(ref))
    out = []
    for mi, ri in pairs:
        if not _in_range(ref[ri].resid, lo, hi):
            continue
        if mobile[mi].ca is None or ref[ri].ca is None:
            continue
        out.append((mi, ri))
    return out


def superpose_onto_reference(iface: dict, pdb_path: Path, ref_chains: dict,
                             groove: dict, *, outlier_cutoff_A: float = 5.0
                             ) -> dict:
    """Move one ternary complex into the reference complex's frame.

    Returns the transformed TCR residues, the RMSD, and how many correspondences
    the outlier pass dropped. The outlier pass exists because the peptide is
    fused into the beta chain in two of these entries, so a global sequence
    alignment can in principle match a peptide residue to a beta-chain residue;
    such a pair is tens of angstroms out of place and would drag the fit.
    """
    res = S.parse_pdb(pdb_path.read_text())
    chains = S.by_chain(res)
    for role, name in (("alpha_chain", iface["alpha_chain"]),
                       ("beta_chain", iface["beta_chain"])):
        if name not in chains:
            raise FootprintError(f"{iface['id']}: no chain {name} ({role})")
    tcr: list[Residue] = []
    for name in iface["tcr_chains"]:
        if name not in chains:
            raise FootprintError(f"{iface['id']}: no TCR chain {name}")
        tcr.extend(chains[name])

    corr: list[tuple[np.ndarray, np.ndarray]] = []
    for key, dom in (("alpha_chain", "alpha1"), ("beta_chain", "beta1")):
        lo, hi = groove[dom]
        mob = chains[iface[key]]
        ref = ref_chains[dom]
        for mi, ri in _groove_pairs(mob, ref, lo, hi):
            corr.append((mob[mi].ca, ref[ri].ca))
    if len(corr) < 50:
        raise FootprintError(
            f"{iface['id']}: only {len(corr)} groove correspondences; the "
            "chain assignment in campaign.yaml is probably wrong")

    mobile = np.array([a for a, _ in corr])
    target = np.array([b for _, b in corr])
    r, t, _ = S.kabsch(mobile, target)
    dev = np.linalg.norm(mobile @ r + t - target, axis=1)
    keep = dev <= outlier_cutoff_A
    dropped = int((~keep).sum())
    if keep.sum() < 50:
        raise FootprintError(f"{iface['id']}: superposition did not converge")
    r, t, rmsd = S.kabsch(mobile[keep], target[keep])
    return {
        "id": iface["id"],
        "pdb_id": iface["pdb_id"],
        "tcr": iface["tcr"],
        "distinct_tcr": iface["distinct_tcr"],
        "correspondences": int(keep.sum()),
        "dropped_outliers": dropped,
        "rmsd_A": round(rmsd, 3),
        "tcr_residues": S.apply_transform(tcr, r, t),
        "tcr_residue_count": len(tcr),
    }


# ------------------------------------------------------------- footprints

def _jaccard(a: set, b: set) -> float:
    if not a and not b:
        return 1.0
    return len(a & b) / len(a | b)


def footprint_of(tcr: list[Residue], ref: list[Residue], cutoff: float
                 ) -> set[int]:
    """Indices into `ref` whose heavy atoms come within `cutoff` of the TCR."""
    hit_ref, _ = S.contact_residues(ref, tcr, cutoff=cutoff)
    return hit_ref


# ------------------------------------------------------------- null model

def _grow_patch(seed: int, size: int, pool: list[int], ca: np.ndarray) -> set[int]:
    """A contiguous patch of `size` pool residues grown outward from `seed`."""
    chosen = [seed]
    remaining = [p for p in pool if p != seed]
    if not remaining:
        return set(chosen)
    dist = np.linalg.norm(ca[remaining] - ca[seed], axis=1)
    while len(chosen) < size and remaining:
        k = int(np.argmin(dist))
        new = remaining.pop(k)
        dist = np.delete(dist, k)
        chosen.append(new)
        if remaining:
            dist = np.minimum(dist, np.linalg.norm(ca[remaining] - ca[new], axis=1))
    return set(chosen)


def null_overlap(sizes: list[int], pool: list[int], ca: np.ndarray,
                 seeds: list[int], draws: int, seed: int) -> dict:
    """Mean pairwise Jaccard of same-sized contiguous patches, `draws` times."""
    rng = np.random.default_rng(seed)
    vals = []
    for _ in range(draws):
        patches = [_grow_patch(int(rng.choice(seeds)), n, pool, ca) for n in sizes]
        pair = [_jaccard(patches[i], patches[j])
                for i in range(len(patches)) for j in range(i + 1, len(patches))]
        vals.append(float(np.mean(pair)))
    arr = np.array(vals)
    return {
        "draws": draws,
        "mean": round(float(arr.mean()), 4),
        "sd": round(float(arr.std()), 4),
        "p95": round(float(np.percentile(arr, 95)), 4),
        "p99": round(float(np.percentile(arr, 99)), 4),
        "max": round(float(arr.max()), 4),
    }


# ----------------------------------------------------------------- the run

def run(spec_path: str | Path, *, cache: str | Path | None = None,
        force: bool = False) -> dict:
    spec_path = Path(spec_path)
    root = spec_path.parent
    spec = yaml.safe_load(spec_path.read_text())
    digest = hashlib.sha256(_canonical(spec).encode()).hexdigest()
    campaign_id = f"{spec['name']}-{digest[:12]}"

    published = root / "published"
    published.mkdir(parents=True, exist_ok=True)
    reg_path = published / "campaign.registered.json"
    if reg_path.exists():
        prior = json.loads(reg_path.read_text())
        if prior["definition_sha256"] != digest and not force:
            raise FootprintError(
                "campaign.yaml has changed since registration.\n"
                f"  registered: {prior['campaign_id']}\n"
                f"  current:    {campaign_id}\n"
                "A campaign is append-only. Copy the directory and register "
                "the change as a new campaign.")
    else:
        reg_path.write_text(json.dumps(
            {"campaign_id": campaign_id, "definition_sha256": digest,
             "definition": spec}, indent=2, sort_keys=True))

    cache_dir = Path(cache) if cache else root / "_work" / "structures"
    meth = spec["method"]
    crit = spec["pass_criteria"]
    refspec = spec["reference"]
    groove = {k: tuple(v) for k, v in refspec["groove_domains"].items()}

    # --------------------------------------------------- reference complex
    ref_path = fetch(refspec["pdb_id"], cache_dir)
    ref_text = ref_path.read_text()
    ref_all = S.parse_pdb(ref_text)
    ref_by = S.by_chain(ref_all)
    a, b, c = (refspec["alpha_chain"], refspec["beta_chain"],
               refspec["peptide_chain"])
    for name in (a, b, c):
        if name not in ref_by:
            raise FootprintError(f"reference {refspec['pdb_id']} has no chain {name}")
    # The complex the footprint is expressed on: both groove domains and the
    # peptide. Only these can be part of a TCR footprint, and restricting the
    # SASA calculation to them keeps it affordable.
    ref_complex: list[Residue] = (
        [r for r in ref_by[a] if _in_range(r.resid, *groove["alpha1"])]
        + [r for r in ref_by[b] if _in_range(r.resid, *groove["beta1"])]
        + list(ref_by[c]))
    ref_chains = {"alpha1": ref_by[a], "beta1": ref_by[b]}
    labels = [f"{r.chain}/{r.resid}/{r.name}" for r in ref_complex]

    # ------------------------------------------------------- superposition
    placed = []
    for iface in spec["interfaces"]:
        pdb_path = fetch(iface["pdb_id"], cache_dir)
        placed.append(superpose_onto_reference(iface, pdb_path, ref_chains,
                                               groove))
    worst_rmsd = max(p["rmsd_A"] for p in placed)

    # ---------------------------------------------------------- footprints
    cutoff = float(meth["contact_cutoff_A"])
    for p in placed:
        p["footprint"] = footprint_of(p["tcr_residues"], ref_complex, cutoff)

    # Free SASA of the whole reference complex, once.
    npts = int(meth["sasa_points_per_atom"])
    probe = float(meth["probe_radius_A"])
    free = S.residue_sasa(ref_complex, probe=probe, n_points=npts)

    for p in placed:
        idx = sorted(p["footprint"])
        p["footprint_residues"] = [labels[i] for i in idx]
        p["footprint_size"] = len(idx)
        p["footprint_free_sasa_A2"] = round(float(free[idx].sum()), 1)

    # -------------------------------------------------- overlap and verdict
    by_tcr: dict[str, set[int]] = {}
    for p in placed:
        by_tcr.setdefault(p["distinct_tcr"], set()).update(p["footprint"])
    tcr_names = sorted(by_tcr)

    pairwise = {}
    for i in range(len(tcr_names)):
        for j in range(i + 1, len(tcr_names)):
            u, v = tcr_names[i], tcr_names[j]
            pairwise[f"{u}|{v}"] = round(_jaccard(by_tcr[u], by_tcr[v]), 4)
    mean_pairwise = round(float(np.mean(list(pairwise.values()))), 4) if pairwise else 1.0

    rep_pair = spec["controls"]["reproducibility"]["pair"]
    rep = {p["id"]: p["footprint"] for p in placed if p["id"] in rep_pair}
    if len(rep) != 2:
        raise FootprintError(f"reproducibility pair {rep_pair} not both present")
    rep_jaccard = round(_jaccard(*rep.values()), 4)

    # ------------------------------------------------------------ consensus
    need = int(meth["consensus_min_distinct_tcrs"])
    counts = np.zeros(len(ref_complex), dtype=int)
    for name in tcr_names:
        for i in by_tcr[name]:
            counts[i] += 1
    consensus = sorted(int(i) for i in np.nonzero(counts >= need)[0])
    consensus_sasa = round(float(free[consensus].sum()), 1)
    consensus_peptide = [labels[i] for i in consensus
                         if ref_complex[i].chain == c]

    # ----------------------------------------- occlusion metric calibration
    occl = {}
    for p in placed:
        bound = S.residue_sasa(ref_complex, probe=probe, n_points=npts,
                               of=consensus, context=p["tcr_residues"])
        denom = free[consensus].sum()
        occl[p["id"]] = round(float(1.0 - bound[consensus].sum() / denom), 4)
    best_occl = max(occl.values())

    # ------------------------------------------------------------ null model
    nullspec = spec["controls"]["null_model"]
    min_sasa = float(nullspec["min_seed_sasa_A2"])
    ca_ok = [i for i, r in enumerate(ref_complex) if r.ca is not None]
    ca = np.zeros((len(ref_complex), 3))
    for i in ca_ok:
        ca[i] = ref_complex[i].ca
    pool = [i for i in ca_ok if free[i] >= min_sasa]
    sizes = [len(by_tcr[n]) for n in tcr_names]
    null = null_overlap(sizes, pool, ca, pool, int(nullspec["draws"]),
                        int(nullspec["seed"]))
    null_threshold = null[f"p{int(spec['pass_criteria']['C1_null_percentile'])}"]

    # -------------------------------------------------------------- verdict
    checks = {
        "P1_superposition": {
            "value": worst_rmsd, "limit": crit["P1_max_superposition_rmsd_A"],
            "pass": worst_rmsd <= crit["P1_max_superposition_rmsd_A"],
            "what": "worst groove-domain superposition RMSD onto the reference"},
        "P2_reproducibility": {
            "value": rep_jaccard, "limit": crit["P2_min_reproducibility_jaccard"],
            "pass": rep_jaccard >= crit["P2_min_reproducibility_jaccard"],
            "what": "two crystallographic copies of the same receptor agree"},
        "P3_shared_patch": {
            "value": mean_pairwise,
            "limit": crit["P3_min_mean_pairwise_jaccard_distinct_tcrs"],
            "pass": mean_pairwise >= crit["P3_min_mean_pairwise_jaccard_distinct_tcrs"],
            "what": "mean pairwise overlap between the distinct receptors"},
        "P4_patch_size": {
            "value": consensus_sasa, "limit": crit["P4_min_consensus_footprint_sasa_A2"],
            "pass": consensus_sasa >= crit["P4_min_consensus_footprint_sasa_A2"],
            "what": "free solvent-accessible area of the consensus footprint"},
        "P5_peptide_in_patch": {
            "value": len(consensus_peptide),
            "limit": crit["P5_min_consensus_peptide_residues"],
            "pass": len(consensus_peptide) >= crit["P5_min_consensus_peptide_residues"],
            "what": "consensus footprint includes the peptide, not only the MHC"},
        "C1_beats_null": {
            "value": mean_pairwise, "limit": null_threshold,
            "pass": mean_pairwise > null_threshold,
            "what": f"overlap beats the {crit['C1_null_percentile']}th percentile "
                    "of same-sized contiguous surface patches"},
        "C2_metric_calibrated": {
            "value": best_occl, "limit": crit["C2_min_tcr_occlusion_of_consensus"],
            "pass": best_occl >= crit["C2_min_tcr_occlusion_of_consensus"],
            "what": "a real receptor, in its crystal pose, buries the footprint"},
    }
    verdict = "PASS" if all(ch["pass"] for ch in checks.values()) else "FAIL"

    report = {
        "campaign_id": campaign_id,
        "definition_sha256": digest,
        "question": spec["question"],
        "verdict": verdict,
        "checks": checks,
        "interfaces": [{k: v for k, v in p.items()
                        if k not in ("tcr_residues", "footprint")} for p in placed],
        "pairwise_jaccard_distinct_tcrs": pairwise,
        "mean_pairwise_jaccard": mean_pairwise,
        "reproducibility_jaccard": rep_jaccard,
        "null_model": null,
        "consensus_footprint": {
            "min_distinct_tcrs": need,
            "residue_count": len(consensus),
            "free_sasa_A2": consensus_sasa,
            "residues": [labels[i] for i in consensus],
            "peptide_residues": consensus_peptide,
            "per_chain_counts": {
                ch: sum(1 for i in consensus if ref_complex[i].chain == ch)
                for ch in (a, b, c)},
        },
        "tcr_occlusion_of_consensus": occl,
        "reference": {
            "pdb_id": refspec["pdb_id"],
            "sha256": hashlib.sha256(ref_text.encode()).hexdigest(),
            "complex_residues": len(ref_complex),
        },
    }
    (published / "footprint.json").write_text(json.dumps(report, indent=2))
    (published / "consensus_footprint.json").write_text(json.dumps({
        "frame": refspec["pdb_id"],
        "campaign_id": campaign_id,
        "contact_cutoff_A": cutoff,
        "probe_radius_A": probe,
        "residues": [labels[i] for i in consensus],
        "free_sasa_A2": consensus_sasa,
    }, indent=2))
    return report


# ------------------------------------------------- the objective function

def _residues_near(complex_res: list[Residue], candidate: list[Residue],
                   radius: float = 8.0) -> list[int]:
    """Residues whose SASA the candidate could possibly change.

    An atom's accessible surface only changes if another atom comes within
    r_i + r_j + 2*probe, at most about 6.2 A for protein heavy atoms. 8 A is a
    safe margin, and skipping the rest is what makes a thousand-pose null
    affordable without a GPU.
    """
    cc, _, ci = S.atom_table(complex_res)
    dc, _, _ = S.atom_table(candidate)
    if len(dc) == 0:
        return []
    hit: set[int] = set()
    step = 2048
    r2 = radius * radius
    for s in range(0, len(cc), step):
        d2 = ((cc[s:s + step, None, :] - dc[None, :, :]) ** 2).sum(axis=2)
        close = (d2 < r2).any(axis=1)
        hit.update(ci[s:s + step][close].tolist())
    return sorted(hit)


def count_clashes(complex_res: list[Residue], candidate: list[Residue], *,
                  clash_distance: float = 2.2) -> int:
    """Atom pairs closer than `clash_distance` between a candidate and a target.

    Pure geometry, and the only part of score_pose that does not need a surface
    area. Separate because score_designs wants the clash count against the FULL
    structure - including the domains the designer never saw - and nothing else
    from it: calling score_pose for that recomputed the whole structure's free
    surface area on every design and threw the answer away.
    """
    cc, _, _ = S.atom_table(complex_res)
    dc, _, _ = S.atom_table(candidate)
    if not len(cc) or not len(dc):
        return 0
    clashes = 0
    step = 2048
    for s in range(0, len(dc), step):
        d2 = ((dc[s:s + step, None, :] - cc[None, :, :]) ** 2).sum(axis=2)
        clashes += int((d2 < clash_distance ** 2).sum())
    return clashes


def score_pose(complex_res: list[Residue], footprint_idx: list[int],
               candidate: list[Residue], *, probe: float = 1.4,
               n_points: int = 256, clash_distance: float = 2.2,
               free: np.ndarray | None = None,
               watch: dict[str, list[int]] | None = None) -> dict:
    """Track B's objective for one placed candidate. Two numbers.

      coverage     A^2 of the footprint's free surface the candidate buries
      specificity  of all area it buries on the complex, the fraction on the
                   footprint

    Coverage on its own rewards being large, which is the failure mode this
    project has already met twice. Specificity can only fall when a candidate
    buries area elsewhere, so the pair cannot be won by size alone. Both are
    pure geometry: a volunteer client recomputes them exactly.

    `watch` names subsets of the complex's residues and adds their buried area
    to the result under those names. It exists because the per-residue areas
    this function already computes were being summed and thrown away, and
    dq8-binder-exposed asks where the off-footprint area lands rather than only
    how much of it there is. Passing nothing leaves the output byte-identical
    to what the earlier campaigns published, which is a requirement: those
    numbers are pinned by content hash in later campaigns' definitions.
    """
    if free is None:
        free = S.residue_sasa(complex_res, probe=probe, n_points=n_points)
    near = _residues_near(complex_res, candidate)
    buried = np.zeros(len(complex_res))
    if near:
        bound_near = S.residue_sasa(complex_res, probe=probe, n_points=n_points,
                                    of=near, context=candidate)
        buried[near] = free[near] - bound_near[near]
    fp = np.array(sorted(footprint_idx), dtype=int)
    total_buried = float(buried.sum())
    fp_buried = float(buried[fp].sum())
    clashes = count_clashes(complex_res, candidate,
                            clash_distance=clash_distance)
    n_atoms = sum(len(r.coords) for r in candidate)
    watched = {}
    for name, idx in (watch or {}).items():
        if name in ("coverage_A2", "total_buried_A2", "specificity",
                    "off_footprint_buried_A2", "hard_clashes"):
            raise FootprintError(
                f"watch name {name!r} would overwrite a measured field")
        sel = np.array(sorted(set(idx)), dtype=int)
        watched[name] = round(float(buried[sel].sum()) if sel.size else 0.0, 1)
    return {
        **watched,
        "coverage_A2": round(fp_buried, 1),
        "coverage_fraction_of_footprint": round(fp_buried / float(free[fp].sum()), 4),
        "total_buried_A2": round(total_buried, 1),
        "specificity": round(fp_buried / total_buried, 4) if total_buried > 0 else 0.0,
        "off_footprint_buried_A2": round(total_buried - fp_buried, 1),
        "candidate_residues": len(candidate),
        "candidate_atoms": int(n_atoms),
        "hard_clashes": clashes,
    }


def score_design(target_pdb: str | Path, design_pdb: str | Path,
                 footprint_json: str | Path, **kw) -> dict:
    """score_pose from files, for a design produced outside this process."""
    fp = json.loads(Path(footprint_json).read_text())
    want = set(fp["residues"])
    target = S.read_structure(Path(target_pdb))
    labels = [f"{r.chain}/{r.resid}/{r.name}" for r in target]
    idx = [i for i, lab in enumerate(labels) if lab in want]
    missing = want - {labels[i] for i in idx}
    if missing:
        raise FootprintError(
            f"{len(missing)} footprint residues are not in {target_pdb}: "
            f"{sorted(missing)[:5]}. The design must be scored against the same "
            "frame the footprint was published in.")
    design = S.read_structure(Path(design_pdb))
    out = score_pose(target, idx, design, **kw)
    out["frame"] = fp.get("frame")
    out["footprint_campaign_id"] = fp.get("campaign_id")
    return out


# ----------------------------------------------------- the random-pose null

def random_rotation(rng: np.random.Generator) -> np.ndarray:
    """A uniformly distributed rotation matrix, via a unit quaternion."""
    q = rng.normal(size=4)
    q /= np.linalg.norm(q)
    w, x, y, z = q
    return np.array([
        [1 - 2 * (y * y + z * z), 2 * (x * y - w * z), 2 * (x * z + w * y)],
        [2 * (x * y + w * z), 1 - 2 * (x * x + z * z), 2 * (y * z - w * x)],
        [2 * (x * z - w * y), 2 * (y * z + w * x), 1 - 2 * (x * x + y * y)]])


def contact_offset(mobile: np.ndarray, fixed: np.ndarray, start: np.ndarray,
                   normal: np.ndarray, touch: float) -> float | None:
    """Largest s for which `mobile + start + normal*s` just touches `fixed`.

    Solved in closed form instead of searched. Along the slide the separation
    of one atom pair is d(s)^2 = s^2 + 2 s (u.n) + |u|^2 with u = a - b + start,
    so the offset at which that pair reaches `touch` is the larger root of a
    quadratic. First contact coming in from far away is the largest such root
    over all pairs. One pass, no iteration, and exact.
    """
    best = -np.inf
    t2 = touch * touch
    step = 256
    bn = fixed @ normal
    b2 = (fixed ** 2).sum(axis=1)
    s0 = start @ normal
    start2 = float(start @ start)
    for k in range(0, len(mobile), step):
        a = mobile[k:k + step]
        # u = a - b + start
        un = (a @ normal)[:, None] - bn[None, :] + s0
        u2 = ((a ** 2).sum(axis=1)[:, None] + b2[None, :]
              - 2.0 * (a @ fixed.T) + start2
              + 2.0 * (a @ start)[:, None] - 2.0 * (fixed @ start)[None, :])
        disc = un * un - u2 + t2
        ok = disc >= 0.0
        if ok.any():
            roots = -un[ok] + np.sqrt(disc[ok])
            best = max(best, float(roots.max()))
    return None if best == -np.inf else best


def place_random_pose(candidate: list[Residue], complex_coords: np.ndarray,
                      footprint_centroid: np.ndarray,
                      complex_centroid: np.ndarray, rng: np.random.Generator,
                      *, touch: float = 3.2) -> list[Residue] | None:
    """Rotate the candidate at random, then slide it in until it just touches.

    Same protein, same size, same shape, same site. Only the orientation is
    random. Returns None if the pose cannot be seated.
    """
    r = random_rotation(rng)
    coords = np.concatenate([x.coords for x in candidate])
    rotated = (coords - coords.mean(axis=0)) @ r
    normal = footprint_centroid - complex_centroid
    normal = normal / np.linalg.norm(normal)

    s = contact_offset(rotated, complex_coords, footprint_centroid, normal,
                       touch)
    if s is None:
        return None
    placed = rotated + footprint_centroid + normal * s
    out, k = [], 0
    for x in candidate:
        n = len(x.atom_names)
        out.append(Residue(x.chain, x.resid, x.name, x.letter, x.atom_names,
                           x.elements, placed[k:k + n]))
        k += n
    return out


def run_objective(spec_path: str | Path, *, cache: str | Path | None = None
                  ) -> dict:
    """Campaign 2: can the objective tell a real receptor from a random pose?"""
    spec_path = Path(spec_path)
    root = spec_path.parent
    spec = yaml.safe_load(spec_path.read_text())
    digest = hashlib.sha256(_canonical(spec).encode()).hexdigest()
    campaign_id = f"{spec['name']}-{digest[:12]}"
    published = root / "published"
    published.mkdir(parents=True, exist_ok=True)
    reg_path = published / "campaign.registered.json"
    if reg_path.exists():
        prior = json.loads(reg_path.read_text())
        if prior["definition_sha256"] != digest:
            raise FootprintError(
                "campaign.yaml has changed since registration.\n"
                f"  registered: {prior['campaign_id']}\n  current:    {campaign_id}")
    else:
        reg_path.write_text(json.dumps(
            {"campaign_id": campaign_id, "definition_sha256": digest,
             "definition": spec}, indent=2, sort_keys=True))

    meth, crit = spec["method"], spec["pass_criteria"]
    refspec, inh = spec["reference"], spec["inherits"]
    groove = {k: tuple(v) for k, v in refspec["groove_domains"].items()}
    cache_dir = Path(cache) if cache else root.parent / "dq8-tcr-footprint" / "_work" / "structures"

    fp = json.loads(Path(inh["footprint_file"]).read_text())
    if fp.get("campaign_id") != inh["footprint_campaign_id"]:
        raise FootprintError(
            f"footprint was published by {fp.get('campaign_id')}, but this "
            f"campaign is pinned to {inh['footprint_campaign_id']}")

    ref_path = fetch(refspec["pdb_id"], cache_dir)
    ref_by = S.by_chain(S.parse_pdb(ref_path.read_text()))
    a, b, c = refspec["alpha_chain"], refspec["beta_chain"], refspec["peptide_chain"]
    ref_complex = ([r for r in ref_by[a] if _in_range(r.resid, *groove["alpha1"])]
                   + [r for r in ref_by[b] if _in_range(r.resid, *groove["beta1"])]
                   + list(ref_by[c]))
    labels = [f"{r.chain}/{r.resid}/{r.name}" for r in ref_complex]
    want = set(fp["residues"])
    fp_idx = [i for i, lab in enumerate(labels) if lab in want]
    if len(fp_idx) != len(want):
        raise FootprintError("footprint residues do not all occur in the reference")

    probe = float(meth["probe_radius_A"])
    npts = int(meth["sasa_points_per_atom"])
    kw = dict(probe=probe, n_points=npts,
              clash_distance=float(meth["clash_distance_A"]),
              free=S.residue_sasa(ref_complex, probe=probe, n_points=npts))

    complex_coords, _, _ = S.atom_table(ref_complex)
    complex_centroid = complex_coords.mean(axis=0)
    fp_coords = np.concatenate([ref_complex[i].coords for i in fp_idx])
    fp_centroid = fp_coords.mean(axis=0)

    observed, nulls = [], []
    nullspec = spec["null_model"]
    rng = np.random.default_rng(int(nullspec["seed"]))
    for iface in spec["interfaces"]:
        placed = superpose_onto_reference(
            iface, fetch(iface["pdb_id"], cache_dir),
            {"alpha1": ref_by[a], "beta1": ref_by[b]}, groove)
        tcr = placed["tcr_residues"]
        rec = score_pose(ref_complex, fp_idx, tcr, **kw)
        rec.update(id=iface["id"], tcr=iface["tcr"], rmsd_A=placed["rmsd_A"],
                   pose="crystallographic")
        observed.append(rec)
        made = 0
        for _ in range(int(nullspec["poses_per_interface"])
                       * int(nullspec["max_attempts_per_pose"])):
            if made >= int(nullspec["poses_per_interface"]):
                break
            pose = place_random_pose(tcr, complex_coords, fp_centroid,
                                     complex_centroid, rng,
                                     touch=float(meth["touch_distance_A"]))
            if pose is None:
                continue
            sc = score_pose(ref_complex, fp_idx, pose, **kw)
            if sc["hard_clashes"] > int(meth["max_clashes_allowed"]):
                continue
            sc.update(id=iface["id"], pose="random")
            nulls.append(sc)
            made += 1
        if made < int(nullspec["poses_per_interface"]) * 0.5:
            raise FootprintError(
                f"{iface['id']}: only {made} null poses could be seated")

    obs_cov = np.array([o["coverage_A2"] for o in observed])
    obs_spec = np.array([o["specificity"] for o in observed])
    null_cov = np.array([n["coverage_A2"] for n in nulls])
    null_spec = np.array([n["specificity"] for n in nulls])
    null_size = np.array([n["candidate_atoms"] for n in nulls], dtype=float)

    cov_sep = float((null_cov < obs_cov.min()).mean())
    spec_sep = float((null_spec < obs_spec.min()).mean())
    null_med_cov_frac = float(np.median(null_cov) / obs_cov.mean())

    def q(x):
        return {k: round(float(np.percentile(x, p)), 4)
                for k, p in (("p5", 5), ("median", 50), ("p95", 95), ("p99", 99))}

    def corr(x, y):
        if x.std() == 0 or y.std() == 0:
            return 0.0
        return round(float(np.corrcoef(x, y)[0, 1]), 4)

    checks = {
        "S1_coverage_separates": {
            "value": round(cov_sep, 4), "limit": crit["S1_min_coverage_separation"],
            "pass": cov_sep >= crit["S1_min_coverage_separation"],
            "what": "random poses scoring below every real receptor on coverage"},
        "S2_specificity_separates": {
            "value": round(spec_sep, 4), "limit": crit["S2_min_specificity_separation"],
            "pass": spec_sep >= crit["S2_min_specificity_separation"],
            "what": "random poses scoring below every real receptor on specificity"},
        "S3_observed_specificity": {
            "value": round(float(obs_spec.min()), 4),
            "limit": crit["S3_min_observed_specificity"],
            "pass": float(obs_spec.min()) >= crit["S3_min_observed_specificity"],
            "what": "every real receptor buries its area on the footprint"},
        "S4_null_not_already_there": {
            "value": round(null_med_cov_frac, 4),
            "limit": crit["S4_max_null_median_coverage_fraction"],
            "pass": null_med_cov_frac <= crit["S4_max_null_median_coverage_fraction"],
            "what": "median random pose does not already achieve most of the coverage"},
    }
    verdict = "PASS" if all(ch["pass"] for ch in checks.values()) else "FAIL"

    shortlist = {
        "coverage_A2_min": round(float(obs_cov.min()), 1),
        "specificity_min": round(float(obs_spec.min()), 3),
        "hard_clashes_max": int(meth["max_clashes_allowed"]),
        "basis": "the weakest of the four observed receptors, so a design has "
                 "to do at least what a real one does",
    }
    report = {
        "campaign_id": campaign_id,
        "definition_sha256": digest,
        "question": spec["question"],
        "verdict": verdict,
        "checks": checks,
        "footprint": {"campaign_id": fp.get("campaign_id"),
                      "residues": len(fp["residues"]),
                      "free_sasa_A2": fp.get("free_sasa_A2")},
        "observed": observed,
        "null": {
            "poses": len(nulls),
            "coverage_A2": q(null_cov),
            "specificity": q(null_spec),
            "r_coverage_vs_atoms": corr(null_cov, null_size),
            "r_specificity_vs_atoms": corr(null_spec, null_size),
        },
        "shortlist_thresholds": shortlist,
    }
    (published / "objective.json").write_text(json.dumps(report, indent=2))
    (published / "shortlist_thresholds.json").write_text(json.dumps(
        {"campaign_id": campaign_id,
         "footprint_file": inh["footprint_file"], **shortlist}, indent=2))
    return report
