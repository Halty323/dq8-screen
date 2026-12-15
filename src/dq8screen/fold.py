"""Track B, campaign 4: the forward fold, and whether to believe it.

The pilot produced ten backbones that score well on geometry and nothing at
all that says the sequences written for them fold into those shapes. That gap
is what this module closes. It is the filter that did the real work in the
published precedent - 100 backbones in, 4 out - and it is the difference
between a shape and a protein.

Three jobs, all either side of a GPU this container does not have:

  fold_inputs   write the JSON RoseTTAFold3 wants, one entry per designed
                sequence, in a seeded order so a budget that runs out leaves
                a random subset and not a selected one
  self_consistency
                superpose a prediction on the backbone its sequence was
                written for, and report the CA RMSD
  score_folds   join that with the geometry table, apply the registered
                thresholds, and run the controls

WHAT COULD GO WRONG HERE AND WOULD NOT LOOK WRONG

RF3 conditions on input coordinates for any token flagged
`is_input_file_templated`, and at inference that flag is honoured. Hand it the
designed backbone as a template and every self-consistency RMSD collapses
towards zero while the run looks entirely normal. Nothing in this module can
detect that from the output alone, which is why the campaign registers a leak
control - one sequence folded from two different input coordinate sets, whose
predictions must agree with each other rather than each with its own input -
and why `fold_inputs` writes sequences, never coordinates.

The second trap is quieter: RF3 reports pLDDT on 0-1, not 0-100. The field's
usual "pLDDT > 80" is 0.80 here. A threshold written as 80 rejects everything
and reads as a campaign where nothing folded.
"""

from __future__ import annotations

import csv
import gzip
import hashlib
import json
import math
from pathlib import Path

import numpy as np
import yaml

from . import footprint as F
from . import structure as S
from .design import DesignError, _groove_residues, map_design


class FoldError(RuntimeError):
    pass


# RF3's own name for an L-protein chain, from atomworks' ChainType table. The
# field is optional - atomworks infers it from the one-letter sequence - but a
# designed sequence that happens to use only the four DNA letters would be
# inferred as DNA, so it is stated rather than left to chance.
POLYPEPTIDE_L = "polypeptide(L)"


# ------------------------------------------------------------- the inputs

def _seeded_order(names: list[str], seed: int) -> list[str]:
    """A deterministic shuffle.

    The fold budget can run out part-way. If sequences were folded in file
    order, the subset that got folded would correlate with whatever file order
    correlates with - batch index, and through it the diffusion batch. If they
    were folded best-first by any score, the subset would be selected on
    something related to what is being measured. A seeded shuffle gives a
    subset that is random with respect to both, and reproducible.
    """
    rng = np.random.default_rng(seed)
    order = list(names)
    perm = rng.permutation(len(order))
    return [order[i] for i in perm]


def binder_from_design(path: str | Path, ref_complex: list[S.Residue], *,
                       max_rmsd_A: float = 1.0) -> dict:
    """The designed binder, with its sequence, out of one design structure.

    Chain letters are not trusted - the target chains are found by sequence
    and whatever is left over is the binder, which is the same validated path
    `design.score_designs` uses. ProteinMPNN writes its designs as CIF with
    the designed sequence on the backbone, so this is where the sequence
    comes from; the FASTA it also writes is a cross-check, not the source,
    because a FASTA has no chains and no coordinates to check against.
    """
    mapped = map_design(S.read_structure(path), ref_complex, max_rmsd_A=max_rmsd_A)
    binder = mapped["binder"]
    seq = S.sequence(binder)
    if "X" in seq:
        raise FoldError(
            f"{Path(path).name}: the binder sequence contains "
            f"{seq.count('X')} unknown residues of {len(seq)}. Something is "
            "wrong with the parse or the file; refusing to fold a sequence "
            "that is partly made up.")
    if len(set(seq)) == 1:
        raise FoldError(
            f"{Path(path).name}: the binder is {len(seq)} copies of one "
            f"residue ({seq[0]}). RFdiffusion3 writes backbones as poly-glycine, "
            "so this is a backbone and not a designed sequence - point this at "
            "ProteinMPNN's output directory, not the design directory.")
    return {"binder": binder, "sequence": seq,
            "binder_residues": mapped["binder_residues"],
            "frame_rmsd_A": mapped["rmsd_A"]}


def fold_inputs(spec_path: str | Path, seq_dir: str | Path,
                out_path: str | Path, *, mode: str = "monomer",
                cache: str | Path | None = None,
                limit: int | None = None) -> dict:
    """Write RF3's input JSON for every designed sequence in `seq_dir`.

    `mode` is "monomer" - the binder alone, which is the self-consistency
    check - or "complex", the binder with the target, which is the only
    measurement in this project of the objective on a structure no part of the
    design pipeline produced.

    NOTE ON THE SCHEMA. RF3's `InferenceInput.from_json_dict` reads
    `data["components"]`. The AlphaFold3-style `{"sequences": [{"protein":
    ...}]}` that ships as an example elsewhere in the same package is for a
    different consumer and raises KeyError here. `sequence`/`id` are accepted
    as aliases of `seq`/`chain_id`.
    """
    if mode not in ("monomer", "complex"):
        raise FoldError(f"mode must be monomer or complex, not {mode!r}")

    spec_path = Path(spec_path)
    spec = yaml.safe_load(spec_path.read_text())
    root = spec_path.parent
    registered = _registered(root, spec)

    cache_dir = Path(cache) if cache else root / "_work" / "structures"
    ref_path = F.fetch(spec["reference"]["pdb_id"], cache_dir)
    ref_by = S.by_chain(S.parse_pdb(ref_path.read_text()))
    kept = _groove_residues(ref_by, spec)
    ref_complex = [r for rs in kept.values() for r in rs]

    paths = sorted({p for pattern in S.STRUCTURE_SUFFIXES
                    for p in Path(seq_dir).glob(pattern)})
    if not paths:
        raise FoldError(
            f"no designed structures in {seq_dir}. Looked for "
            f"{', '.join(S.STRUCTURE_SUFFIXES)}. ProteinMPNN writes these only "
            "with --write_structures 1.")

    by_name = {p.stem.replace(".cif", ""): p for p in paths}
    seed = int(spec["fold"]["seed"])
    order = _seeded_order(sorted(by_name), seed)

    entries, errors = [], []
    for name in order:
        try:
            got = binder_from_design(
                by_name[name], ref_complex,
                max_rmsd_A=float(spec["method"]["max_frame_rmsd_A"]))
        except (FoldError, DesignError, S.StructureError) as exc:
            errors.append({"design": name, "error": str(exc)})
            continue

        components = [{"seq": got["sequence"], "chain_id": "A",
                       "chain_type": POLYPEPTIDE_L}]
        if mode == "complex":
            # Chain letters here are RF3's, not 1JK8's. The scorer finds the
            # target by sequence afterwards and never reads them back.
            for letter, (_, residues) in zip("BCD", kept.items()):
                components.append({"seq": S.sequence(residues),
                                   "chain_id": letter,
                                   "chain_type": POLYPEPTIDE_L})
        entries.append({"name": f"{name}__{mode}", "components": components})
        if limit is not None and len(entries) >= limit:
            break

    if not entries:
        raise FoldError(
            f"no foldable sequences found in {seq_dir}; "
            f"{len(errors)} structure(s) were refused. First: "
            f"{errors[0]['error'] if errors else 'none'}")

    out_path = Path(out_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(entries, indent=2))
    return {"campaign_id": registered["campaign_id"], "mode": mode,
            "written": len(entries), "refused": errors,
            "order_seed": seed, "path": str(out_path)}


# ------------------------------------------------------- self-consistency

def self_consistency(prediction: list[S.Residue], design_binder: list[S.Residue],
                     *, min_match: int = 20) -> dict:
    """CA RMSD between a prediction and the backbone its sequence came from.

    The two should hold the same sequence, so the correspondence is found by
    aligning them rather than by assuming position order: RF3 renumbers, and
    a prediction that lost a residue would otherwise shift every pair after it
    and return a large RMSD for a structure that is actually right.

    The prediction is superposed onto the design, so the number returned is a
    shape comparison and says nothing about where either sits in space. That
    is deliberate - the binder's placement on the target is already measured by
    coverage and specificity, and mixing the two would make a design that
    folds correctly in the wrong place indistinguishable from one that folds
    wrongly in the right place.
    """
    pred_seq = S.sequence(prediction)
    design_seq = S.sequence(design_binder)
    matched = S.matched_pairs(pred_seq, design_seq)
    if len(matched) < min_match:
        raise FoldError(
            f"prediction and design share only {len(matched)} aligned "
            f"residues (need {min_match}); they are not the same sequence. "
            f"predicted {len(pred_seq)} residues, design {len(design_seq)}")

    pairs = [(prediction[i].ca, design_binder[j].ca) for i, j in matched
             if prediction[i].ca is not None and design_binder[j].ca is not None]
    if len(pairs) < min_match:
        raise FoldError(
            f"only {len(pairs)} of {len(matched)} aligned residues have a CA "
            "atom in both structures")

    mobile = np.array([a for a, _ in pairs])
    target = np.array([b for _, b in pairs])
    _, _, rmsd = S.kabsch(mobile, target)
    return {"rmsd_A": round(float(rmsd), 4),
            "aligned_residues": len(pairs),
            "identity": round(len(matched) / max(len(design_seq), 1), 4)}


def scramble_consistency(prediction: list[S.Residue],
                         design_binder: list[S.Residue]) -> dict:
    """CA RMSD of a decoy's prediction against the backbone it was shuffled from.

    Position i against position i, not by alignment. The decoy's sequence is a
    permutation of the design's, so there is no sequence correspondence to
    find: a global alignment of a sequence against its own shuffle returns
    whatever collinear matches the shuffle happened to leave, so the number
    would depend on the shuffle rather than on the shape, and for some decoys
    the overlap would fall under self_consistency's minimum and the control
    would return an error instead of a measurement. Position against position
    is the same rule for every decoy, and it asks the question the control is
    for: did a shuffle of this composition fold onto this backbone.
    """
    if len(prediction) != len(design_binder):
        raise FoldError(
            f"the decoy's prediction has {len(prediction)} residues and the "
            f"backbone it was shuffled from has {len(design_binder)}. A "
            "composition-preserving shuffle has the same length, so these are "
            "not the same design.")
    pairs = [(p.ca, d.ca) for p, d in zip(prediction, design_binder)
             if p.ca is not None and d.ca is not None]
    if len(pairs) < 20:
        raise FoldError(
            f"only {len(pairs)} of {len(prediction)} positions have a CA atom "
            "in both structures")
    _, _, rmsd = S.kabsch(np.array([a for a, _ in pairs]),
                          np.array([b for _, b in pairs]))
    return {"rmsd_A": round(float(rmsd), 4), "aligned_residues": len(pairs),
            "identity": None}


# ------------------------------------------------------------- RF3 output

def read_confidences(path: str | Path) -> dict:
    """One `*_summary_confidences.json`, with the mislabelled key renamed.

    RF3 writes per-chain pLDDT under the key `chain_ptm`. It is not pTM. The
    key is left in place and a correctly named copy added, so that nothing
    downstream reads a pLDDT as a pTM, and nothing breaks if upstream fixes
    the name.
    """
    doc = json.loads(Path(path).read_text())
    if "chain_ptm" in doc and "chain_plddt" not in doc:
        doc["chain_plddt"] = doc["chain_ptm"]
    return doc


def find_prediction(fold_dir: str | Path, example_id: str) -> dict:
    """The model and confidences RF3 wrote for one example, if it wrote any.

    A prediction whose mean pLDDT falls below RF3's early-stopping threshold
    gets a ranking_scores.csv saying so and NO model file. That is a recorded
    failure - the model folded it and did not believe the result - and must not
    be confused with an input that never ran.
    """
    base = Path(fold_dir) / example_id
    if not base.is_dir():
        return {"found": False, "early_stopped": False, "reason": "no output directory"}

    ranking = base / f"{example_id}_ranking_scores.csv"
    early = False
    if ranking.is_file():
        text = ranking.read_text()
        early = "early_stopped" in text.splitlines()[0] and "True" in text

    model = None
    for suffix in (".cif", ".cif.gz", ".pdb"):
        candidate = base / f"{example_id}_model{suffix}"
        if candidate.is_file():
            model = candidate
            break
    if model is None:
        return {"found": False, "early_stopped": early,
                "reason": "early stopped below the pLDDT threshold" if early
                          else "no model file"}

    summary = base / f"{example_id}_summary_confidences.json"
    return {"found": True, "early_stopped": False, "model": model,
            "confidences": summary if summary.is_file() else None}


def interface_pae(doc: dict) -> float | None:
    """The worst mean inter-chain PAE involving the binder.

    RF3 gives `chain_pair_pae` as an NxN matrix with None on the diagonal.
    Chain 0 is the binder in every input this module writes. The worst pair is
    taken rather than the mean, because a binder that is confidently placed
    against one chain of the MHC and vaguely against the other is not
    confidently placed.
    """
    matrix = doc.get("chain_pair_pae")
    if not matrix or not isinstance(matrix, list) or len(matrix) < 2:
        return None
    row = matrix[0]
    values = [v for i, v in enumerate(row) if i != 0 and v is not None]
    column = [matrix[i][0] for i in range(1, len(matrix))
              if matrix[i] and matrix[i][0] is not None]
    values.extend(column)
    return round(float(max(values)), 3) if values else None


# ------------------------------------------------- statistics, numpy only

def mann_whitney_u(a, b, *, alternative: str = "less") -> dict:
    """Mann-Whitney U with a tie-corrected normal approximation.

    numpy only, like everything else a volunteer client has to run. The
    approximation is the standard one and is appropriate at these sample
    sizes; it is reported with the U statistic and the rank-biserial effect
    size, because a p-value alone from n=10 against n=100 would be the kind of
    number this project exists to avoid quoting.
    """
    a = np.asarray(a, dtype=float)
    b = np.asarray(b, dtype=float)
    n1, n2 = len(a), len(b)
    if n1 == 0 or n2 == 0:
        raise FoldError("Mann-Whitney U needs both samples to be non-empty")

    joined = np.concatenate([a, b])
    order = np.argsort(joined, kind="mergesort")
    ranks = np.empty(len(joined), dtype=float)
    sorted_values = joined[order]
    i = 0
    while i < len(sorted_values):
        j = i
        while j + 1 < len(sorted_values) and sorted_values[j + 1] == sorted_values[i]:
            j += 1
        ranks[order[i:j + 1]] = (i + j) / 2.0 + 1.0
        i = j + 1

    r1 = ranks[:n1].sum()
    u1 = r1 - n1 * (n1 + 1) / 2.0
    u2 = n1 * n2 - u1

    _, counts = np.unique(joined, return_counts=True)
    tie_term = float(np.sum(counts ** 3 - counts))
    mu = n1 * n2 / 2.0
    sigma_sq = (n1 * n2 / 12.0) * ((n1 + n2 + 1) - tie_term / ((n1 + n2) * (n1 + n2 - 1)))
    sigma = math.sqrt(sigma_sq) if sigma_sq > 0 else 0.0

    if sigma == 0.0:
        p = 1.0
        z = 0.0
    else:
        # Continuity correction, in the direction of the hypothesis.
        if alternative == "less":
            z = (u1 - mu + 0.5) / sigma
            p = 0.5 * math.erfc(-z / math.sqrt(2.0))
        elif alternative == "greater":
            z = (u1 - mu - 0.5) / sigma
            p = 0.5 * math.erfc(z / math.sqrt(2.0))
        elif alternative == "two-sided":
            z = (abs(u1 - mu) - 0.5) / sigma
            p = math.erfc(z / math.sqrt(2.0))
        else:
            raise FoldError(f"unknown alternative {alternative!r}")

    return {"U": round(float(u1), 2), "U_other": round(float(u2), 2),
            "z": round(float(z), 4), "p": round(float(min(1.0, max(0.0, p))), 6),
            "alternative": alternative,
            # Rank-biserial: +1 means every value of `a` exceeds every value of
            # `b`, -1 the reverse, 0 no tendency either way.
            "rank_biserial": round(float(2.0 * u1 / (n1 * n2) - 1.0), 4),
            "n_a": n1, "n_b": n2}


def _corr(x, y) -> float | None:
    x = np.asarray(x, dtype=float)
    y = np.asarray(y, dtype=float)
    if len(x) < 3 or x.std() == 0 or y.std() == 0:
        return None
    return round(float(np.corrcoef(x, y)[0, 1]), 4)


# ----------------------------------------------------------------- scoring

def _registered(root: Path, spec: dict) -> dict:
    reg = root / "published" / "campaign.registered.json"
    if not reg.exists():
        raise FoldError("campaign is not registered; run design-prepare first")
    doc = json.loads(reg.read_text())
    digest = hashlib.sha256(F._canonical(spec).encode()).hexdigest()
    if doc["definition_sha256"] != digest:
        raise FoldError(
            "campaign.yaml no longer matches its registration; results now "
            "would not belong to the published campaign")
    return doc


def _design_of(example_id: str) -> str:
    """`0_model_3_b0_d2__monomer` -> `0_model_3_b0_d2`."""
    return example_id.rsplit("__", 1)[0]


def _backbone_of(design: str) -> str:
    """`0_model_3_b0_d2` -> `0_model_3`: which backbone a sequence came from.

    ProteinMPNN appends `_b<batch>_d<design>`. Several sequences share a
    backbone, and a per-backbone count is what the funnel reports.
    """
    parts = design.split("_")
    while len(parts) > 1 and (parts[-1].startswith("b") or parts[-1].startswith("d")) \
            and parts[-1][1:].isdigit():
        parts.pop()
    return "_".join(parts)


def score_folds(spec_path: str | Path, seq_dir: str | Path,
                fold_dir: str | Path, *, mode: str = "monomer",
                cache: str | Path | None = None) -> dict:
    """Score every prediction in `fold_dir` against the registered criteria.

    `mode` picks the arm: "monomer" is the self-consistency screen, "complex"
    adds ipTM, the interface PAE and the geometry of the predicted complex,
    and "scramble" is the registered decoy control - the same thresholds, on
    shuffled sequences, with a positional correspondence instead of an
    alignment (see scramble_consistency).
    """
    if mode not in ("monomer", "complex", "scramble"):
        raise FoldError(
            f"mode must be monomer, complex or scramble, not {mode!r}")
    spec_path = Path(spec_path)
    root = spec_path.parent
    spec = yaml.safe_load(spec_path.read_text())
    registered = _registered(root, spec)
    crit = spec["pass_criteria"]
    published = root / "published"
    published.mkdir(parents=True, exist_ok=True)

    cache_dir = Path(cache) if cache else root / "_work" / "structures"
    ref_path = F.fetch(spec["reference"]["pdb_id"], cache_dir)
    ref_all = S.parse_pdb(ref_path.read_text())
    ref_by = S.by_chain(ref_all)
    kept = _groove_residues(ref_by, spec)
    ref_complex = [r for rs in kept.values() for r in rs]

    # The complex arm re-measures the objective on the PREDICTED complex, which
    # is registered as a pass criterion of its own: a design whose placement
    # only exists in the structure the designer generated has not been checked
    # by anything independent. None of this is needed for the monomer arm,
    # where there is no target in the prediction to measure against.
    geom = None
    if mode == "complex":
        meth = spec["method"]
        fp = json.loads(Path(spec["inherits"]["footprint_file"]).read_text())
        labels = [f"{r.chain}/{r.resid}/{r.name}" for r in ref_complex]
        want = set(fp["residues"])
        fp_idx = [i for i, lab in enumerate(labels) if lab in want]
        if len(fp_idx) != len(want):
            raise FoldError(
                "footprint residues are not all present in the reference")
        geom = {
            "probe": float(meth["probe_radius_A"]),
            "npts": int(meth["sasa_points_per_atom"]),
            "clash_d": float(meth["clash_distance_A"]),
            "fp_idx": fp_idx,
        }
        geom["free"] = S.residue_sasa(ref_complex, probe=geom["probe"],
                                      n_points=geom["npts"])

    designs = {}
    for pattern in S.STRUCTURE_SUFFIXES:
        for p in Path(seq_dir).glob(pattern):
            designs[p.stem.replace(".cif", "")] = p
    if not designs:
        raise FoldError(f"no designed structures in {seq_dir}")

    rows, errors = [], []
    for name in sorted(designs):
        example_id = f"{name}__{mode}"
        found = find_prediction(fold_dir, example_id)
        if not found["found"]:
            errors.append({"design": name, "example_id": example_id,
                           "error": found["reason"],
                           "early_stopped": found["early_stopped"]})
            continue
        try:
            design_binder = binder_from_design(
                designs[name], ref_complex,
                max_rmsd_A=float(spec["method"]["max_frame_rmsd_A"]))
            predicted = S.read_structure(found["model"])
            placed = None
            if mode == "complex":
                placed = map_design(
                    predicted, ref_complex,
                    max_rmsd_A=float(spec["method"]["max_frame_rmsd_A"]))
                predicted = placed["binder"]
            sc = (scramble_consistency(predicted, design_binder["binder"])
                  if mode == "scramble"
                  else self_consistency(predicted, design_binder["binder"]))
        except (FoldError, DesignError, S.StructureError) as exc:
            errors.append({"design": name, "example_id": example_id,
                           "error": str(exc), "early_stopped": False})
            continue

        conf = read_confidences(found["confidences"]) if found["confidences"] else {}
        plddt = conf.get("overall_plddt")
        row = {
            "design": name,
            "backbone": _backbone_of(name),
            "binder_residues": design_binder["binder_residues"],
            "self_consistency_rmsd_A": sc["rmsd_A"],
            "aligned_residues": sc["aligned_residues"],
            "overall_plddt": plddt,
            "ptm": conf.get("ptm"),
            "iptm": conf.get("iptm"),
            "interface_pae_A": interface_pae(conf),
            "has_clash": conf.get("has_clash"),
            "ranking_score": conf.get("ranking_score"),
        }
        row["folds"] = bool(
            row["self_consistency_rmsd_A"] <= crit["max_self_consistency_rmsd_A"]
            and plddt is not None
            and plddt >= crit["min_overall_plddt"])

        if geom is not None:
            # ipTM, interface PAE and the geometry of the predicted complex are
            # all registered pass criteria and all apply here and only here.
            # They were in campaign.yaml before any code read them, which is
            # how this gap was found: the row carried ipTM and interface PAE
            # as columns and nothing ever compared them with their thresholds.
            pg = F.score_pose(ref_complex, geom["fp_idx"], predicted,
                              probe=geom["probe"], n_points=geom["npts"],
                              clash_distance=geom["clash_d"], free=geom["free"])
            pclash = F.count_clashes(ref_all, predicted,
                                     clash_distance=geom["clash_d"])
            row.update({
                "predicted_frame_rmsd_A": placed["rmsd_A"],
                "predicted_coverage_A2": pg["coverage_A2"],
                "predicted_specificity": pg["specificity"],
                "predicted_total_buried_A2": pg["total_buried_A2"],
                "predicted_off_footprint_A2": round(
                    pg["total_buried_A2"] - pg["coverage_A2"], 1),
                "predicted_clashes_full_structure": pclash,
            })
            row["predicted_complex_clears_geometry"] = bool(
                pg["coverage_A2"] >= crit["min_coverage_A2"]
                and pg["specificity"] >= crit["min_specificity"]
                and pclash <= crit["max_hard_clashes"])
            row["iptm_ok"] = bool(row["iptm"] is not None
                                  and row["iptm"] >= crit["min_iptm"])
            row["interface_pae_ok"] = bool(
                row["interface_pae_A"] is not None
                and row["interface_pae_A"] <= crit["max_interface_pae_A"])
            row["folds"] = bool(
                row["folds"] and row["iptm_ok"] and row["interface_pae_ok"]
                and row["predicted_complex_clears_geometry"])
        rows.append(row)

    rows.sort(key=lambda r: (r["self_consistency_rmsd_A"],
                             -(r["overall_plddt"] or 0.0)))

    lengths = [r["binder_residues"] for r in rows]
    report = {
        "campaign_id": registered["campaign_id"],
        "mode": mode,
        "predictions_scored": len(rows),
        "predictions_missing": len(errors),
        "early_stopped": sum(1 for e in errors if e.get("early_stopped")),
        "failures": errors,
        "folding": sum(1 for r in rows if r["folds"]),
        "backbones_with_a_folding_sequence": len(
            {r["backbone"] for r in rows if r["folds"]}),
        "backbones_seen": len({r["backbone"] for r in rows}),
        "thresholds": {
            "max_self_consistency_rmsd_A": crit["max_self_consistency_rmsd_A"],
            "min_overall_plddt": crit["min_overall_plddt"],
            "plddt_scale": "0-1, not 0-100",
            **({"min_iptm": crit["min_iptm"],
                "max_interface_pae_A": crit["max_interface_pae_A"],
                "min_coverage_A2": crit["min_coverage_A2"],
                "min_specificity": crit["min_specificity"],
                "max_hard_clashes": crit["max_hard_clashes"]}
               if mode == "complex" else
               {"not_applied_in_this_arm": [
                   "min_iptm", "max_interface_pae_A",
                   "predicted_complex_must_clear_geometry"]}),
        },
        "confounder": {
            "r_rmsd_vs_binder_residues": _corr(
                [r["self_consistency_rmsd_A"] for r in rows], lengths),
            "r_plddt_vs_binder_residues": _corr(
                [r["overall_plddt"] or np.nan for r in rows], lengths)
            if all(r["overall_plddt"] is not None for r in rows) else None,
            "limit": crit.get("max_abs_confounder_correlation"),
        },
        "expected_passing": crit.get("expected_passing_note"),
        "predictions": rows,
    }
    if mode == "scramble":
        # The verdict the control was registered with, stated here so that a
        # reader does not have to apply it by eye to a table of ten rows.
        folding = report["folding"]
        report["decoy"] = {
            "registered_limit":
                "more than one of ten clearing the self-consistency filter "
                "means the filter is not discriminating and the monomer arm "
                "fails as a screen, whatever the designs scored",
            "scrambles_scored": len(rows),
            "scrambles_clearing_the_filter": folding,
            "filter_discriminates": bool(folding <= 1),
            "correspondence": "positional, not aligned - see scramble_consistency",
        }
        if len(rows) != 10:
            report["decoy"]["caveat"] = (
                f"the limit was registered for ten decoys and {len(rows)} were "
                "scored; read it as a rate, not as a count")

    for key in ("r_rmsd_vs_binder_residues", "r_plddt_vs_binder_residues"):
        value = report["confounder"][key]
        report["confounder"][f"{key}_pass"] = (
            None if value is None
            else abs(value) < crit["max_abs_confounder_correlation"])

    (published / f"folds_{mode}.json").write_text(json.dumps(report, indent=2))
    if rows:
        with (published / f"folds_{mode}.csv").open("w", newline="") as fh:
            writer = csv.DictWriter(fh, fieldnames=list(rows[0]))
            writer.writeheader()
            writer.writerows(rows)
    return report


def scramble(sequence: str, seed: int) -> str:
    """A composition-preserving shuffle.

    The decoy control. A self-consistency filter that passes a scramble is
    measuring how foldable an amino-acid composition is, not whether this
    sequence folds into this backbone, which is the same mistake the peptide
    track's models made with hydrophobicity.
    """
    rng = np.random.default_rng(seed)
    letters = list(sequence)
    rng.shuffle(letters)
    return "".join(letters)


def write_scramble_inputs(spec_path: str | Path, seq_dir: str | Path,
                          out_path: str | Path, *, count: int = 10,
                          cache: str | Path | None = None) -> dict:
    """Input JSON for the scramble decoy control."""
    spec_path = Path(spec_path)
    spec = yaml.safe_load(spec_path.read_text())
    root = spec_path.parent
    _registered(root, spec)
    seed = int(spec["fold"]["seed"])

    cache_dir = Path(cache) if cache else root / "_work" / "structures"
    ref_path = F.fetch(spec["reference"]["pdb_id"], cache_dir)
    ref_by = S.by_chain(S.parse_pdb(ref_path.read_text()))
    ref_complex = [r for rs in _groove_residues(ref_by, spec).values() for r in rs]

    designs = {}
    for pattern in S.STRUCTURE_SUFFIXES:
        for p in Path(seq_dir).glob(pattern):
            designs[p.stem.replace(".cif", "")] = p
    entries = []
    for offset, name in enumerate(_seeded_order(sorted(designs), seed)):
        if len(entries) >= count:
            break
        try:
            got = binder_from_design(designs[name], ref_complex,
                                     max_rmsd_A=float(spec["method"]["max_frame_rmsd_A"]))
        except (FoldError, DesignError, S.StructureError):
            continue
        entries.append({
            "name": f"{name}__scramble",
            "components": [{"seq": scramble(got["sequence"], seed + offset),
                            "chain_id": "A", "chain_type": POLYPEPTIDE_L}],
        })
    if not entries:
        raise FoldError(f"no sequences to scramble in {seq_dir}")
    out_path = Path(out_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(entries, indent=2))
    return {"written": len(entries), "order_seed": seed, "path": str(out_path)}


def groove_rmsd(prediction: list[S.Residue], reference: list[S.Residue], *,
                min_match: int = 100) -> dict:
    """CA RMSD of a predicted target against the crystal structure.

    The interpretability control for the complex arm. The MHC chains are
    folded single-sequence like everything else, and a predicted interface on
    a misfolded target would be a confident number about nothing. Note this is
    not a blind test of RF3 - 1JK8 is in the PDB and almost certainly in its
    training data - and it is not meant to be. All the complex arm needs from
    it is that the target geometry is right.
    """
    pred_by = S.by_chain(prediction)
    ref_by = S.by_chain(reference)
    pairs = []
    used = set()
    scored = []
    for dch, drs in pred_by.items():
        dseq = S.sequence(drs)
        for rch, rrs in ref_by.items():
            rseq = S.sequence(rrs)
            if not rseq or not dseq:
                continue
            matched = S.matched_pairs(dseq, rseq)
            scored.append((len(matched), dch, rch, matched))
    scored.sort(key=lambda c: -c[0])
    for _, dch, rch, matched in scored:
        if dch in used or rch in used:
            continue
        used.add(dch)
        used.add(rch)
        for di, ri in matched:
            if pred_by[dch][di].ca is not None and ref_by[rch][ri].ca is not None:
                pairs.append((pred_by[dch][di].ca, ref_by[rch][ri].ca))
    if len(pairs) < min_match:
        raise FoldError(
            f"only {len(pairs)} CA correspondences between the prediction and "
            f"the reference; expected at least {min_match}")
    mobile = np.array([a for a, _ in pairs])
    target = np.array([b for _, b in pairs])
    _, _, rmsd = S.kabsch(mobile, target)
    return {"rmsd_A": round(float(rmsd), 4), "aligned_residues": len(pairs)}


def read_fasta(path: str | Path) -> list[tuple[str, str]]:
    """Every record in a FASTA, gzipped or not.

    Used only to cross-check what ProteinMPNN wrote into its CIFs. It is not
    the source of the sequences: the ProteinMPNN FASTA carries no chain
    labels, so on a four-chain input there is nothing in it that says where
    the binder ends and the target begins.
    """
    path = Path(path)
    opener = gzip.open if path.suffix == ".gz" else open
    records, header, chunks = [], None, []
    with opener(path, "rt") as handle:
        for line in handle:
            line = line.strip()
            if not line:
                continue
            if line.startswith(">"):
                if header is not None:
                    records.append((header, "".join(chunks)))
                header, chunks = line[1:], []
            else:
                chunks.append(line)
    if header is not None:
        records.append((header, "".join(chunks)))
    return records


def design_stem(filename: str) -> str:
    """`0_model_4.cif.gz` -> `0_model_4`.

    The geometry table names designs by file and the fold table names them by
    ProteinMPNN stem, so joining the two means stripping the suffix - and
    `Path.stem` gets `.cif.gz` wrong, leaving `0_model_4.cif`.
    """
    name = Path(filename).name
    for suffix in (".cif.gz", ".pdb.gz", ".cif", ".pdb"):
        if name.endswith(suffix):
            return name[: -len(suffix)]
    return name


def survivors(spec_path: str | Path, *, mode: str = "monomer") -> dict:
    """Sequences that cleared the geometry thresholds AND the fold filter.

    The gate for the complex arm. It is a conjunction of two pre-registered
    thresholds, not a top-N ranking, which is what keeps the complex arm from
    being a selection on the thing it then measures.
    """
    published = Path(spec_path).parent / "published"
    geometry_path = published / "designs.json"
    folds_path = published / f"folds_{mode}.json"
    for path in (geometry_path, folds_path):
        if not path.is_file():
            raise FoldError(f"{path} is missing; score that arm first")

    geometry = json.loads(geometry_path.read_text())
    folds = json.loads(folds_path.read_text())
    passing_backbones = {design_stem(d["design"])
                         for d in geometry["designs"] if d["passes"]}
    folding = [p for p in folds["predictions"] if p["folds"]]
    kept = [p["design"] for p in folding if p["backbone"] in passing_backbones]
    return {
        "designs": sorted(kept),
        "count": len(kept),
        "backbones_passing_geometry": len(passing_backbones),
        "sequences_folding": len(folding),
        "note": ("both criteria, registered in advance. A sequence that folds "
                 "on a backbone that misses the geometry thresholds is not a "
                 "survivor, and neither is a well-placed backbone whose "
                 "sequences do not fold."),
    }
