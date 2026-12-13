"""Peptide competition for the DQ8 groove: the model, and the held-out test.

Why this module exists: four docking scoring functions failed to rank small
molecules against this groove (see campaigns/dq8-electrostatics). The peptide
form of the same target has 2,741 measured DQ8 affinities instead of three, and
they are continuous and span four orders of magnitude. See
campaigns/dq8-peptide-competition/SURVEY.md.

The method here is deliberately simple and transparent: a position-specific
scoring matrix over the 9-residue binding core, made pan-allele by combining
the matrices of other class II alleles, weighted by how similar their
groove-lining residues are to DQ8's. It never sees a DQ8 measurement.

It is NOT a reimplementation of NetMHCIIpan and must not be compared against
numbers produced by running that program: its academic licence forbids
publishing benchmark results run on it, and this project publishes everything.
Published numbers from its own papers are the only fair comparison. See the
licensing section of SURVEY.md.
"""

from __future__ import annotations

import glob
import hashlib
import json
import math
import statistics as st
from collections import defaultdict
from datetime import datetime, timezone
from pathlib import Path

import yaml

from .campaign import CampaignError, _canonical

AA = "ACDEFGHIKLMNPQRSTVWY"
CORE = 9
MAX_IC50 = 50000.0

# Kyte-Doolittle hydropathy, for the confounder check only. A score that tracks
# hydrophobicity is doing what the docking scores did with molecular size.
KD = {
    "A": 1.8, "C": 2.5, "D": -3.5, "E": -3.5, "F": 2.8, "G": -0.4, "H": -3.2,
    "I": 4.5, "K": -3.9, "L": 3.8, "M": 1.9, "N": -3.5, "P": -1.6, "Q": -3.5,
    "R": -4.5, "S": -0.8, "T": -0.7, "V": 4.2, "W": -0.9, "Y": -1.3,
}


# ------------------------------------------------------------------- labels
def to_target(ic50: float) -> float:
    """The IEDB/NetMHC convention: 1 - log(IC50)/log(50000), clipped to [0, 1]."""
    return max(0.0, min(1.0, 1.0 - math.log(ic50) / math.log(MAX_IC50)))


def binder(target: float, nm: float = 500.0) -> bool:
    """500 nM is the conventional class II binder threshold."""
    return target >= to_target(nm)


# -------------------------------------------------------------------- model
def fit_pssm(rows: list[tuple[str, float]]) -> list[dict[str, float]]:
    """Affinity-weighted residue log-odds at each core position.

    A peptide's true 9-residue core is unknown, so every 9-mer window
    contributes. The signal survives because the real core recurs across
    peptides and the wrong windows do not.
    """
    counts = [defaultdict(float) for _ in range(CORE)]
    background: dict[str, float] = defaultdict(float)
    for pep, y in rows:
        for start in range(len(pep) - CORE + 1):
            for i, c in enumerate(pep[start:start + CORE]):
                counts[i][c] += y
                background[c] += 1.0
    bg_total = sum(background.values()) or 1.0
    pssm = []
    for i in range(CORE):
        total = sum(counts[i].values()) or 1.0
        pssm.append({
            c: math.log(((counts[i][c] + 0.5) / (total + 0.5 * len(AA)))
                        / ((background[c] + 0.5) / (bg_total + 0.5 * len(AA))))
            for c in AA
        })
    return pssm


def score_peptide(pssm: list[dict[str, float]], pep: str) -> float:
    """Best 9-mer window. The groove holds one core; the rest hangs out of it."""
    best = -1e9
    for start in range(len(pep) - CORE + 1):
        best = max(best, sum(pssm[i][c] for i, c in enumerate(pep[start:start + CORE])))
    return best


def blosum_similarity(a: str, b: str) -> float:
    """BLOSUM62 score between two aligned pseudosequences.

    The pseudosequences are the groove-lining residues, already position-aligned
    by construction, so no alignment step is needed.
    """
    from Bio.Align import substitution_matrices

    mat = substitution_matrices.load("BLOSUM62")
    total = 0.0
    for x, y in zip(a, b):
        if x == "X" or y == "X":
            continue
        try:
            total += float(mat[x, y])
        except KeyError:
            continue
    return total


def combine(pssms: dict[str, list[dict[str, float]]], weights: dict[str, float]):
    """Weighted mean of per-allele matrices."""
    total = sum(weights.values()) or 1.0
    out = []
    for i in range(CORE):
        out.append({
            c: sum(weights[a] * pssms[a][i][c] for a in pssms) / total
            for c in AA
        })
    return out


def blend(pan: list[dict[str, float]], own: list[dict[str, float]],
          weight_own: float) -> list[dict[str, float]]:
    """Mix a pan-allele prior with a matrix fitted on the target allele itself.

    The first campaign showed that transfer alone loses to a per-allele tally:
    the groove's preferences are only partly shared across class II. The prior
    should therefore be a prior, not the whole model.
    """
    return [
        {c: (1.0 - weight_own) * pan[i][c] + weight_own * own[i][c] for c in AA}
        for i in range(CORE)
    ]


def transfer_weights(target_pseudo: str, pseudo: dict[str, str],
                     temperature: float) -> dict[str, float]:
    """Softmax over pseudosequence similarity, normalised so the scale of the
    BLOSUM sum does not change what the temperature means."""
    sims = {a: blosum_similarity(target_pseudo, s) for a, s in pseudo.items()}
    values = list(sims.values())
    if not values:
        return {}
    lo, hi = min(values), max(values)
    span = (hi - lo) or 1.0
    return {a: math.exp(((v - hi) / span) / temperature) for a, v in sims.items()}


# ------------------------------------------------------------------ metrics
def spearman(xs: list[float], ys: list[float]) -> float:
    def rank(v):
        order = sorted(range(len(v)), key=lambda i: v[i])
        r = [0.0] * len(v)
        i = 0
        while i < len(order):
            j = i
            while j + 1 < len(order) and v[order[j + 1]] == v[order[i]]:
                j += 1
            avg = (i + j) / 2 + 1
            for k in range(i, j + 1):
                r[order[k]] = avg
            i = j + 1
        return r
    return pearson(rank(xs), rank(ys))


def pearson(xs: list[float], ys: list[float]) -> float:
    if len(xs) < 3:
        return float("nan")
    mx, my = st.mean(xs), st.mean(ys)
    num = sum((a - mx) * (b - my) for a, b in zip(xs, ys))
    den = (sum((a - mx) ** 2 for a in xs) * sum((b - my) ** 2 for b in ys)) ** 0.5
    return num / den if den else float("nan")


def auc(scores: list[float], labels: list[bool]) -> float:
    """Probability that a random binder outranks a random non-binder."""
    pos = [s for s, l in zip(scores, labels) if l]
    neg = [s for s, l in zip(scores, labels) if not l]
    if not pos or not neg:
        return float("nan")
    wins = sum((p > n) + 0.5 * (p == n) for p in pos for n in neg)
    return wins / (len(pos) * len(neg))


# --------------------------------------------------------------------- data
def load_pseudosequences(path: Path) -> dict[str, str]:
    out = {}
    for line in path.read_text().splitlines():
        parts = line.split()
        if len(parts) >= 2:
            out[parts[0]] = parts[1]
    return out


def load_ba(directory: Path) -> dict[str, dict[str, float]]:
    """allele -> peptide -> target, from the NetMHCIIpan BA partitions."""
    out: dict[str, dict[str, float]] = defaultdict(dict)
    for path in sorted(directory.glob("*_BA*.txt")):
        for line in path.read_text().splitlines():
            parts = line.split()
            if len(parts) < 3:
                continue
            pep, target, allele = parts[0], parts[1], parts[2]
            if len(pep) < CORE or any(c not in AA for c in pep):
                continue
            out[allele][pep] = float(target)
    return out


def load_iedb_folds(directory: Path, allele: str,
                    split: str = "test") -> list[list[tuple[str, float]]]:
    """The IEDB similarity-reduced partitions, used exactly as they ship."""
    folds = []
    for k in range(5):
        path = directory / f"{allele}_{split}_nooverlap_{k}.txt"
        if not path.exists():
            continue
        rows = []
        for line in path.read_text().splitlines():
            parts = line.rstrip("\n").split("\t")
            if len(parts) < 7:
                continue
            pep, ineq, val = parts[4], parts[5], parts[6]
            if ineq != "=" or len(pep) < CORE or any(c not in AA for c in pep):
                continue
            rows.append((pep, to_target(float(val))))
        folds.append(rows)
    return folds


def scrambles(pep: str, n: int, seed: int) -> list[str]:
    """Composition-preserving shuffles: same residues, order destroyed."""
    import random

    rng = random.Random(seed)
    chars = list(pep)
    out, seen = [], {pep}
    while len(out) < n:
        rng.shuffle(chars)
        candidate = "".join(chars)
        if candidate in seen:
            continue
        seen.add(candidate)
        out.append(candidate)
    return out


# ---------------------------------------------------------------------- run
def _choose_temperature(pssms, pseudo, candidates, holdout_alleles, ba):
    """Pick the transfer temperature by leave-one-allele-out, on training
    alleles only. DQ8 is never involved, so this cannot tune on the test."""
    results = {}
    for t in candidates:
        aucs = []
        for held in holdout_alleles:
            others = {a: p for a, p in pssms.items() if a != held}
            weights = transfer_weights(
                pseudo[held], {a: pseudo[a] for a in others}, t)
            pssm = combine(others, weights)
            rows = list(ba[held].items())
            s = [score_peptide(pssm, p) for p, _ in rows]
            lab = [binder(y) for _, y in rows]
            value = auc(s, lab)
            if value == value:                             # not NaN
                aucs.append(value)
        results[t] = st.mean(aucs) if aucs else float("nan")
    best = max(results, key=lambda t: results[t])
    return best, results


def _choose_blend(pssms, pseudo, candidates, holdout_alleles, ba, temperature,
                  train_fraction, seed):
    """Pick the blend weight by leave-one-allele-out on training alleles only.

    Each held-out allele stands in for DQ8: a slice of its own measurements
    plays the part of DQ8's training fold, the rest is scored. The target allele
    never takes part, so this cannot tune on the test set.
    """
    import random

    results = {}
    for w in candidates:
        aucs = []
        for held in holdout_alleles:
            rows = sorted(ba[held].items())
            rng = random.Random(seed)
            rng.shuffle(rows)
            cut = max(CORE, int(len(rows) * train_fraction))
            own_rows, test_rows = rows[:cut], rows[cut:]
            if len(test_rows) < 20:
                continue
            others = {a: pm for a, pm in pssms.items() if a != held}
            weights = transfer_weights(
                pseudo[held], {a: pseudo[a] for a in others}, temperature)
            mixed = blend(combine(others, weights), fit_pssm(own_rows), w)
            s = [score_peptide(mixed, pep) for pep, _ in test_rows]
            lab = [binder(y) for _, y in test_rows]
            value = auc(s, lab)
            if value == value:
                aucs.append(value)
        results[w] = st.mean(aucs) if aucs else float("nan")
    best = max(results, key=lambda w: results[w])
    return best, results


def _alignment_grid(spec: dict) -> list[tuple[int, float, float, float]]:
    """Every configuration the campaign registered, in a fixed order."""
    return [
        (int(k), float(s), float(m), float(w))
        for k in spec["component_candidates"]
        for s in spec["sharpness_candidates"]
        for m in spec["smoothing_candidates"]
        for w in spec["prior_weight_candidates"]
    ]


def _choose_alignment(pssms, pseudo, holdout_alleles, ba, temperature, spec):
    """Pick the alignment-learning configuration by leave-one-allele-out.

    Identical in shape to `_choose_blend`: a slice of each held-out training
    allele stands in for DQ8's training fold, the rest is scored, and the target
    allele never takes part. The DQ8 folds cannot influence the choice.
    """
    import random

    from . import align

    train_fraction = float(spec["holdout_train_fraction"])
    seed = int(spec["seed"])
    results = {}
    for config in _alignment_grid(spec):
        k, sharpness, smoothing, prior_weight = config
        aucs = []
        for held in holdout_alleles:
            rows = sorted(ba[held].items())
            rng = random.Random(seed)
            rng.shuffle(rows)
            cut = max(CORE, int(len(rows) * train_fraction))
            own_rows, test_rows = rows[:cut], rows[cut:]
            if len(test_rows) < 20:
                continue
            others = {a: pm for a, pm in pssms.items() if a != held}
            weights = transfer_weights(
                pseudo[held], {a: pseudo[a] for a in others}, temperature)
            prior = align.prior_array(combine(others, weights))
            mats, _ = align.fit(
                own_rows, k=k, sharpness=sharpness,
                restarts=int(spec["restarts"]),
                iterations=int(spec["iterations"]), seed=seed,
                smoothing=smoothing, prior=prior, prior_weight=prior_weight)
            scores = align.score(mats, [pep for pep, _ in test_rows])
            value = auc(scores, [binder(y) for _, y in test_rows])
            if value == value:
                aucs.append(value)
        results[config] = st.mean(aucs) if aucs else float("nan")
    best = max(results, key=lambda c: results[c])
    return best, results


def component_separation(mats) -> float:
    """Largest absolute difference between any two components.

    A mixture that collapses to one motif is a one-component model wearing a
    bigger number, so the manifest has to say which it was.
    """
    k = mats.shape[0]
    if k < 2:
        return 0.0
    return max(
        float(abs(mats[i] - mats[j]).max())
        for i in range(k) for j in range(i + 1, k)
    )


def run(root: str | Path) -> dict:
    root = Path(root)
    spec_path = root / "campaign.yaml"
    if not spec_path.exists():
        raise CampaignError(f"no campaign.yaml in {root}")
    spec = yaml.safe_load(spec_path.read_text())
    digest = hashlib.sha256(_canonical(spec).encode()).hexdigest()
    campaign_id = f"{spec['name']}-{digest[:12]}"

    published = root / "published"
    published.mkdir(parents=True, exist_ok=True)
    reg_path = published / "campaign.registered.json"
    if reg_path.exists():
        prior = json.loads(reg_path.read_text())
        if prior["definition_sha256"] != digest:
            raise CampaignError(
                "campaign.yaml changed after registration. Copy the directory "
                "and register the change as a new campaign."
            )
    else:
        reg_path.write_text(json.dumps(
            {"campaign_id": campaign_id, "definition_sha256": digest,
             "definition": spec}, indent=2, sort_keys=True))

    data = spec["data"]
    ba_dir = Path(data["netmhciipan_ba_dir"])
    iedb_dir = Path(data["iedb_similarity_reduced_dir"])
    for path in (ba_dir, iedb_dir):
        if not path.exists():
            raise CampaignError(
                f"{path} missing. The fetch commands are in "
                "campaigns/dq8-peptide-competition/SURVEY.md"
            )

    pseudo_all = load_pseudosequences(ba_dir / data["pseudosequence_file"])
    ba = load_ba(ba_dir)
    target_allele = data["target_allele"]
    excluded = set(data["excluded_alleles"])

    train_alleles = [
        a for a, rows in ba.items()
        if a not in excluded and a in pseudo_all
        and len(rows) >= int(data["min_peptides_per_allele"])
    ]
    if target_allele in train_alleles:
        raise CampaignError("the target allele is in the training set")

    pssms = {a: fit_pssm(list(ba[a].items())) for a in train_alleles}
    pseudo = {a: pseudo_all[a] for a in train_alleles}

    method = spec["method"]
    holdout = sorted(train_alleles)[::int(method["temperature_holdout_stride"])]
    temperature, sweep = _choose_temperature(
        pssms, pseudo, [float(t) for t in method["temperature_candidates"]],
        holdout, ba)

    weights = transfer_weights(pseudo_all[target_allele], pseudo, temperature)
    pan_pssm = combine(pssms, weights)
    prior_array_cache = None
    if method.get("alignment"):
        from . import align

        prior_array_cache = align.prior_array(pan_pssm)

    # Optional, and absent from the first campaign's definition so that it
    # reproduces byte for byte: blend the pan-allele prior with a matrix fitted
    # on the target allele's own training fold.
    blend_spec = method.get("in_allele_blend")
    blend_weight, blend_sweep = None, None
    if blend_spec:
        blend_weight, blend_sweep = _choose_blend(
            pssms, pseudo, [float(w) for w in blend_spec["weight_candidates"]],
            holdout, ba, temperature,
            float(blend_spec["holdout_train_fraction"]),
            int(blend_spec["holdout_seed"]))

    # Optional, and absent from the first two campaigns' definitions so that
    # they reproduce byte for byte: learn the binding register and allow more
    # than one motif, instead of counting every window and taking the best.
    align_spec = method.get("alignment")
    align_config, align_sweep = None, None
    if align_spec:
        align_config, align_sweep = _choose_alignment(
            pssms, pseudo, holdout, ba, temperature, align_spec)

    # Every peptide any training allele was measured against. A DQ8 test
    # peptide also present here is still a fair pan-allele prediction, but it
    # leaks peptide identity: promiscuous binders bind many alleles. The
    # disjoint subset is the clean number and is reported separately.
    seen_peptides = {p for a in train_alleles for p in ba[a]}

    folds = load_iedb_folds(iedb_dir, data["iedb_allele_name"])
    train_folds = (load_iedb_folds(iedb_dir, data["iedb_allele_name"], "train")
                   if (blend_spec or align_spec) else [])
    per_fold, disjoint_scores, disjoint_labels = [], [], []
    all_scores, all_targets, all_peps = [], [], []
    separations, objectives = [], []
    scorer = None
    for k, rows in enumerate(folds):
        if align_spec:
            from . import align

            components, sharpness, smoothing, prior_weight = align_config
            mats, objective = align.fit(
                train_folds[k], k=components, sharpness=sharpness,
                restarts=int(align_spec["restarts"]),
                iterations=int(align_spec["iterations"]),
                seed=int(align_spec["seed"]), smoothing=smoothing,
                prior=prior_array_cache, prior_weight=prior_weight)
            separations.append(round(component_separation(mats), 3))
            objectives.append(round(objective, 1))
            scorer = lambda pep, _m=mats: align.score_one(_m, pep)
        elif blend_spec:
            # Fold k's own training partition, the same data the floor used.
            pssm = blend(pan_pssm, fit_pssm(train_folds[k]), blend_weight)
            scorer = lambda pep, _p=pssm: score_peptide(_p, pep)
        else:
            scorer = lambda pep, _p=pan_pssm: score_peptide(_p, pep)
        s = [scorer(p) for p, _ in rows]
        y = [v for _, v in rows]
        lab = [binder(v) for v in y]
        per_fold.append({
            "fold": k, "n": len(rows), "binders": sum(lab),
            "spearman": round(spearman(s, y), 3), "auc": round(auc(s, lab), 3),
        })
        all_scores += s
        all_targets += y
        all_peps += [p for p, _ in rows]
        for pep, value, sc in zip([p for p, _ in rows], y, s):
            if pep not in seen_peptides:
                disjoint_scores.append(sc)
                disjoint_labels.append(binder(value))

    mean_spearman = st.mean(f["spearman"] for f in per_fold)
    mean_auc = st.mean(f["auc"] for f in per_fold)

    confounders = {
        "score_vs_peptide_length_r": round(
            pearson(all_scores, [float(len(p)) for p in all_peps]), 3),
        "score_vs_hydrophobicity_r": round(
            pearson(all_scores, [st.mean(KD[c] for c in p) for p in all_peps]), 3),
    }

    control = spec["controls"]
    epitope = control["positive"]["sequence"]
    decoys = scrambles(epitope, int(control["n_scrambles"]),
                       int(control["scramble_seed"]))
    epitope_score = scorer(epitope)
    decoy_scores = [scorer(d) for d in decoys]
    better = sum(1 for d in decoy_scores if d > epitope_score)
    epitope_fraction = better / len(decoy_scores)

    crit = spec["pass_criteria"]
    checks = {
        "beats_floor_spearman": mean_spearman > float(crit["floor_spearman"]),
        "beats_floor_auc": mean_auc > float(crit["floor_auc"]),
        "beats_floor_auc_on_peptides_never_seen": (
            auc(disjoint_scores, disjoint_labels) > float(crit["floor_auc"])
        ),
        "length_confounder_within_limit": (
            abs(confounders["score_vs_peptide_length_r"])
            <= float(crit["max_abs_confounder_correlation"])
        ),
        "hydrophobicity_confounder_within_limit": (
            abs(confounders["score_vs_hydrophobicity_r"])
            <= float(crit["max_abs_confounder_correlation"])
        ),
        "epitope_in_top_fraction_of_scrambles": (
            epitope_fraction <= float(crit["epitope_max_rank_fraction"])
        ),
    }

    manifest = {
        "campaign_id": campaign_id,
        "definition_sha256": digest,
        "run_utc": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "training_alleles": len(train_alleles),
        "training_peptides": sum(len(ba[a]) for a in train_alleles),
        "target_allele": target_allele,
        "target_allele_peptides_used_in_training": (
            0 if not (blend_spec or align_spec)
            else sum(len(f) for f in train_folds)),
        "transfer_temperature": temperature,
        "in_allele_blend_weight": blend_weight,
        "alignment_configuration": (
            None if align_config is None else {
                "components": align_config[0], "sharpness": align_config[1],
                "smoothing": align_config[2], "prior_weight": align_config[3],
            }),
        "alignment_sweep_on_training_alleles": (
            None if align_sweep is None
            else {"k{0}_sharp{1}_smooth{2}_prior{3}".format(*c):
                  (None if v != v else round(v, 4))
                  for c, v in align_sweep.items()}),
        "alignment_component_separation_per_fold": separations or None,
        "alignment_training_objective_per_fold": objectives or None,
        "in_allele_blend_sweep_on_training_alleles": (
            None if blend_sweep is None
            else {str(w): (None if v != v else round(v, 4))
                  for w, v in blend_sweep.items()}),
        "temperature_sweep_on_training_alleles": {
            str(t): (None if v != v else round(v, 4)) for t, v in sweep.items()
        },
        "nearest_training_alleles": [
            a for a, _ in sorted(weights.items(), key=lambda kv: -kv[1])[:5]
        ],
        "per_fold": per_fold,
        "mean_spearman": round(mean_spearman, 3),
        "mean_auc": round(mean_auc, 3),
        "peptides_never_seen_in_training": {
            "n": len(disjoint_scores),
            "binders": sum(disjoint_labels),
            "auc": round(auc(disjoint_scores, disjoint_labels), 3),
        },
        "confounders": confounders,
        "positive_control": {
            "name": control["positive"]["name"],
            "sequence": epitope,
            "scrambles": len(decoy_scores),
            "scrambles_scoring_better": better,
            "rank_fraction": round(epitope_fraction, 4),
            "limit": float(crit["epitope_max_rank_fraction"]),
        },
        "floor": {"spearman": float(crit["floor_spearman"]),
                  "auc": float(crit["floor_auc"]),
                  "source": crit["floor_source"]},
        "checks": checks,
        "passed": all(checks.values()),
        "caveat": (
            "A ranking metric on measured affinity is not a demonstration that "
            "a peptide blocks presentation in a cell. It is the computable "
            "proxy, chosen because it has measured labels; the assay is still "
            "the arbiter."
        ),
    }
    (published / "manifest.json").write_text(
        json.dumps(manifest, indent=2, sort_keys=True))
    return manifest
