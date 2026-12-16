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
                limit: int | None = None,
                msa_dir: str | Path | None = None,
                names: list[str] | None = None) -> dict:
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

    `msa_dir` attaches an alignment to each TARGET chain in complex mode, as
    `msa_path` on that component - a key `InferenceInput.from_json_dict` reads
    and passes to atomworks, which loads it in preference to searching its own
    directories. The binder never gets one and there is none to give it: a de
    novo sequence has no homologs, and the self-consistency measurement would
    be meaningless if it did. This is why campaign 4's complex arm could not be
    interpreted - RF3 folded the target itself to 18.5 A single-sequence - and
    it is a sequence alignment, not a template: no coordinate is passed.

    `names` restricts the output to a given list of designs, which is how the
    complex arm folds a registered slate instead of everything in `seq_dir`.
    A name that is not there is reported in `missing` rather than skipped
    silently: the slate is chosen by a registered rule and a slate that quietly
    shrinks is a different slate.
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

    # Alignments, if any were asked for. Absolute paths: rf3 runs with its own
    # working directory and a relative msa_path would simply not be found -
    # and a chain whose alignment is not found is folded single-sequence with
    # no error, which is the failure this is here to end.
    alignments: dict[str, str] = {}
    if msa_dir is not None:
        if mode != "complex":
            raise FoldError(
                "msa_dir is only for the complex arm. The monomer arm folds "
                "the binder alone, a de novo sequence with no homologs, and "
                "there is no alignment to give it.")
        msa_dir = Path(msa_dir)
        for ref_chain in kept:
            candidate = msa_dir / f"{ref_chain}.a3m"
            if candidate.is_file():
                alignments[ref_chain] = str(candidate.resolve())
        if not alignments:
            raise FoldError(
                f"msa_dir {msa_dir} holds no alignment for any target chain "
                f"(looked for {', '.join(c + '.a3m' for c in kept)}). Folding "
                "the complex without them is what campaign 4 already did, and "
                "its target control refused the arm; run scripts/fetch_msas.py "
                "first.")

    by_name = {p.stem.replace(".cif", ""): p for p in paths}
    seed = int(spec["fold"]["seed"])
    missing: list[str] = []
    if names is None:
        order = _seeded_order(sorted(by_name), seed)
    else:
        # The slate's own order is kept: it was fixed by the registered rule,
        # and re-shuffling it would undo the cut order the budget guard needs.
        order = [n for n in names if n in by_name]
        missing = [n for n in names if n not in by_name]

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
            # target by sequence afterwards and never reads them back - but an
            # alignment is named by the REFERENCE's chain letter, because that
            # is the chain it was computed for.
            for letter, (ref_chain, residues) in zip("BCD", kept.items()):
                component = {"seq": S.sequence(residues),
                             "chain_id": letter,
                             "chain_type": POLYPEPTIDE_L}
                if ref_chain in alignments:
                    component["msa_path"] = alignments[ref_chain]
                components.append(component)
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
            "order_seed": seed, "path": str(out_path),
            "alignments": alignments,
            "slate": None if names is None else list(names),
            "missing_from_slate": missing,
            "chains_without_an_alignment": [c for c in kept
                                            if c not in alignments]}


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


def _csv_fieldnames(rows: list[dict]) -> list[str]:
    """Every column any row has, in first-seen order.

    NOT `list(rows[0])`, which is what this used to be. The rows of one arm are
    not all the same shape: a predicted complex whose target landed outside the
    frame tolerance carries `geometry_not_applied` and one that landed inside
    does not, so whether the CSV could be written at all depended on which
    prediction happened to sort first. Found by the full-scale rehearsal the
    first time its fixture was made to produce both kinds - which is the whole
    argument for rehearsing at full scale, and for a fixture that does not only
    feed the pipeline the easy case.
    """
    fields: list[str] = []
    for row in rows:
        for key in row:
            if key not in fields:
                fields.append(key)
    return fields

def predicted_frame_tolerance(spec: dict) -> float:
    """How far a PREDICTED target may sit from the reference and still be it.

    A separate number from `max_frame_rmsd_A`, which is the same question asked
    of a DESIGNED structure, and the two have no business sharing a value.
    rfd3 copies the target coordinates, so a design recovers the frame to
    0.0395 A (median over all 250 designs of campaigns 4 and 5) and 1.0 A is
    generous. A predictor rebuilds the target from sequence, so the best this
    pipeline has ever managed is 1.229 A - the binder-free control, with
    alignments, which is as good as it gets - and 1.0 A is not generous, it is
    impossible.

    Campaign 5 registered 1.0 A and applied it to its predicted complexes. All
    25 therefore had their geometry NOT APPLIED, which read at first like 25
    failures and was really a threshold no correct result could have met. The
    criterion had code, passed tests/test_registered_criteria.py, and passed a
    full-scale rehearsal whose synthetic complexes copied the target and
    recovered the frame to 0.0004 A. That is the fault class this function
    exists to close, together with the reachability block every campaign now
    carries.

    A campaign that registers no `max_predicted_frame_rmsd_A` keeps the old
    behaviour exactly, because campaigns 4 and 5 are published and their
    numbers must keep reproducing.
    """
    meth = spec["method"]
    value = meth.get("max_predicted_frame_rmsd_A", meth["max_frame_rmsd_A"])
    return float(value)


def interface_verdict(crit: dict, row: dict) -> bool:
    """Whether a predicted complex's interface counts as confident.

    `pass_criteria.interface_criterion` decides, and it is registered rather
    than assumed:

      "interface_pae"  interface PAE alone. What campaign 6 registers.
      "both" / absent  ipTM AND interface PAE. What campaigns 4 and 5
                       registered, kept so their reports reproduce.

    The reason for the change is in campaign 5's own decoy, not in a
    preference. Five composition-preserving shuffles were folded WITH the
    target through the same path: all 25 designed complexes and all 5 shuffles
    cleared ipTM >= 0.50, over ranges that overlap completely, while interface
    PAE put 2 of 25 designs and 0 of 5 shuffles under 10 A and the shuffles'
    best was worse than the designs' median. ipTM is the fifth confidence
    metric in this project a shuffle has walked through. Keeping it in a
    conjunction would let the pair pass on the strength of one half, which is
    how campaign 5's control passed; keeping it as a column loses nothing,
    because it is still measured, still reported and still compared with the
    decoy.
    """
    which = crit.get("interface_criterion", "both")
    if which == "interface_pae":
        return bool(row["interface_pae_ok"])
    if which in ("both", None):
        return bool(row["iptm_ok"] and row["interface_pae_ok"])
    raise FoldError(
        f"unknown pass_criteria.interface_criterion {which!r}; expected "
        "'interface_pae' or 'both'")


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


def fisher_exact_less(a: int, b: int, c: int, d: int) -> dict:
    """One-sided Fisher exact test on a 2x2 table, exact and numpy-free.

        rows    = the two campaigns
        columns = clears the criterion / does not
        a, b    = this campaign: clearing, not clearing
        c, d    = the comparison campaign: clearing, not clearing

    The alternative is that THIS campaign's proportion is LOWER, so the p-value
    is the hypergeometric probability of `a` or fewer successes in the first
    row given both margins. Summed with math.comb, which is exact integer
    arithmetic: no approximation, no scipy, and no normal limit to worry about
    at these counts.

    Why Fisher rather than a binomial test against 0.56: the comparison
    proportion is itself an estimate from a hundred designs, and a binomial
    test would treat it as known and claim more significance than the data
    carry.
    """
    for name, value in (("a", a), ("b", b), ("c", c), ("d", d)):
        if int(value) != value or value < 0:
            raise FoldError(f"Fisher exact needs non-negative counts; {name}={value!r}")
    a, b, c, d = int(a), int(b), int(c), int(d)
    row1, row2 = a + b, c + d
    col1, total = a + c, a + b + c + d
    if row1 == 0 or row2 == 0 or col1 == 0 or (b + d) == 0:
        # A margin of zero leaves nothing to test: every table with these
        # margins is the observed one.
        return {"p": 1.0, "table": [[a, b], [c, d]],
                "proportion_here": (a / row1) if row1 else None,
                "proportion_there": (c / row2) if row2 else None,
                "alternative": "less",
                "note": "a zero margin leaves only one possible table"}

    def prob(k: int) -> float:
        return (math.comb(row1, k) * math.comb(row2, col1 - k)
                / math.comb(total, col1))

    lo = max(0, col1 - row2)
    p = sum(prob(k) for k in range(lo, a + 1))
    return {"p": round(float(min(1.0, max(0.0, p))), 6),
            "table": [[a, b], [c, d]],
            "proportion_here": round(a / row1, 4),
            "proportion_there": round(c / row2, 4),
            "alternative": "less"}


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
                names: list[str] | None = None,
                cache: str | Path | None = None) -> dict:
    """Score every prediction in `fold_dir` against the registered criteria.

    `mode` picks the arm: "monomer" is the self-consistency screen, "complex"
    adds ipTM, the interface PAE and the geometry of the predicted complex,
    and "scramble" is the registered decoy control - the same thresholds, on
    shuffled sequences, with a positional correspondence instead of an
    alignment (see scramble_consistency).

    "scramble_complex" is campaign 5's second decoy, and the one nothing in
    this project had ever run: a shuffled binder folded WITH the target,
    through the complex path, to find out whether ipTM and the interface PAE
    tell a designed binder from a shuffle of it. If they do not, a confident
    complex means two chains were given to the model and the complex arm is not
    a screen. Its registered verdict is the CONFIDENCE conjunction - ipTM and
    interface PAE - not the full pass, because the full pass also contains
    geometry thresholds a shuffle was never going to clear and clearing those
    is not what would invalidate the arm.
    """
    if mode not in ("monomer", "complex", "scramble", "scramble_complex"):
        raise FoldError(
            "mode must be monomer, complex, scramble or scramble_complex, "
            f"not {mode!r}")
    is_complex = mode in ("complex", "scramble_complex")
    is_scramble = mode in ("scramble", "scramble_complex")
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
    if is_complex:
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

    # An arm that folds a slate, rather than everything, has to be scored
    # against the slate. Without this the decoy and complex arms enumerate all
    # four hundred and fifty sequences and report four hundred and twenty five
    # "no output directory" failures for predictions nobody asked for, which
    # buries the five or twenty five that were queued.
    not_designed: list[str] = []
    if names is not None:
        not_designed = [n for n in names if n not in designs]
        designs = {n: designs[n] for n in names if n in designs}
        if not designs:
            raise FoldError(
                f"none of the {len(names)} queued designs are in {seq_dir}")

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
            frame_ok = True
            if is_complex:
                # MEASURE the placement, then judge it, rather than refusing
                # inside map_design. The protection against a wrong chain
                # mapping is min_match and min_identity_fraction, not the
                # RMSD; the RMSD says whether the predicted target is close
                # enough to 1JK8 for geometry measured in 1JK8's frame to mean
                # anything. Those are different questions, and conflating them
                # threw away ipTM, interface PAE, pLDDT and the
                # self-consistency RMSD - none of which need the frame - for
                # every complex in campaign 5.
                placed = map_design(predicted, ref_complex,
                                    max_rmsd_A=float("inf"))
                predicted = placed["binder"]
                frame_ok = placed["rmsd_A"] <= predicted_frame_tolerance(spec)
            sc = (scramble_consistency(predicted, design_binder["binder"])
                  if is_scramble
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
            row["predicted_frame_rmsd_A"] = placed["rmsd_A"]
            row["max_frame_rmsd_A"] = predicted_frame_tolerance(spec)
            row["frame_recovered"] = bool(frame_ok)
            if frame_ok:
                pg = F.score_pose(ref_complex, geom["fp_idx"], predicted,
                                  probe=geom["probe"], n_points=geom["npts"],
                                  clash_distance=geom["clash_d"],
                                  free=geom["free"])
                pclash = F.count_clashes(ref_all, predicted,
                                         clash_distance=geom["clash_d"])
                row.update({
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
            else:
                # The geometry criteria are NOT APPLIED, not failed, and not
                # caveated: coverage and specificity are measured in 1JK8's
                # frame, and this prediction's target is not in it. Campaign 4
                # refused its whole complex arm the same way rather than
                # reporting a number with a footnote.
                row.update({
                    "predicted_coverage_A2": None,
                    "predicted_specificity": None,
                    "predicted_total_buried_A2": None,
                    "predicted_off_footprint_A2": None,
                    "predicted_clashes_full_structure": None,
                    "predicted_complex_clears_geometry": None,
                    "geometry_not_applied": (
                        f"the predicted target sits {placed['rmsd_A']:.3f} A "
                        f"from {registered.get('reference', {}).get('pdb_id', '1JK8')}, "
                        f"over the registered tolerance of "
                        f"{predicted_frame_tolerance(spec)} A. Coverage and "
                        "specificity are defined in that frame, so they are "
                        "not applied to this prediction."),
                })
            row["iptm_ok"] = bool(row["iptm"] is not None
                                  and row["iptm"] >= crit["min_iptm"])
            row["interface_pae_ok"] = bool(
                row["interface_pae_A"] is not None
                and row["interface_pae_A"] <= crit["max_interface_pae_A"])
            interface_ok = interface_verdict(crit, row)
            row["confident_interface"] = interface_ok
            row["interface_criterion"] = crit.get("interface_criterion", "both")
            # A prediction whose geometry could not be applied cannot pass:
            # `predicted_complex_must_clear_geometry` is registered true, and
            # an unapplied criterion is not a cleared one.
            row["folds"] = bool(
                row["folds"] and interface_ok
                and row["predicted_complex_clears_geometry"] is True)
        rows.append(row)

    rows.sort(key=lambda r: (r["self_consistency_rmsd_A"],
                             -(r["overall_plddt"] or 0.0)))

    lengths = [r["binder_residues"] for r in rows]
    report = {
        "campaign_id": registered["campaign_id"],
        "mode": mode,
        "predictions_scored": len(rows),
        "predictions_missing": len(errors),
        **({"queued": len(names), "queued_without_a_sequence": not_designed}
           if names is not None else {}),
        "early_stopped": sum(1 for e in errors if e.get("early_stopped")),
        "failures": errors,
        "folding": sum(1 for r in rows if r["folds"]),
        "backbones_with_a_folding_sequence": len(
            {r["backbone"] for r in rows if r["folds"]}),
        "backbones_seen": len({r["backbone"] for r in rows}),
        **({"frame_recovered": sum(1 for r in rows
                                   if r.get("frame_recovered")),
            "geometry_not_applied": sum(1 for r in rows
                                        if r.get("geometry_not_applied")),
            "confident_interface": sum(1 for r in rows
                                       if r.get("confident_interface")),
            "clearing_iptm": sum(1 for r in rows if r.get("iptm_ok")),
            "clearing_interface_pae": sum(1 for r in rows
                                          if r.get("interface_pae_ok")),
            "predicted_frame_rmsd_A_median": _median(
                [r["predicted_frame_rmsd_A"] for r in rows
                 if r.get("predicted_frame_rmsd_A") is not None], 3),
            } if is_complex else {}),
        "thresholds": {
            "max_self_consistency_rmsd_A": crit["max_self_consistency_rmsd_A"],
            "min_overall_plddt": crit["min_overall_plddt"],
            "plddt_scale": "0-1, not 0-100",
            **({"min_iptm": crit["min_iptm"],
                "max_interface_pae_A": crit["max_interface_pae_A"],
                "min_coverage_A2": crit["min_coverage_A2"],
                "min_specificity": crit["min_specificity"],
                "max_hard_clashes": crit["max_hard_clashes"]}
               if is_complex else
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
    if is_scramble:
        # The verdict the control was registered with, stated here so that a
        # reader does not have to apply it by eye to a table of ten rows.
        if mode == "scramble":
            registered_n = 10
            clearing = report["folding"]
            limit = ("more than one of ten clearing the self-consistency "
                     "filter means the filter is not discriminating and the "
                     "monomer arm fails as a screen, whatever the designs "
                     "scored")
            measures = "the self-consistency filter"
        else:
            registered_n = 5
            clearing = sum(1 for r in rows if r.get("confident_interface"))
            # The limit is written on whichever criterion the campaign
            # registered, because campaign 5 judged this control on the
            # conjunction and passed it at 0 of 5 while 5 of 5 cleared ipTM:
            # the pair passed on the strength of one half, and a limit that
            # does not say which half was doing the work reads as if both were.
            if crit.get("interface_criterion") == "interface_pae":
                cleared = (f"worst interface PAE <= "
                           f"{crit['max_interface_pae_A']} (ipTM is reported "
                           "for these decoys and is not a criterion)")
                measures = "the complex confidence filter (interface PAE)"
            else:
                cleared = (f"BOTH ipTM >= {crit['min_iptm']} and worst "
                           f"interface PAE <= {crit['max_interface_pae_A']}")
                measures = "the complex confidence filter (ipTM and interface PAE)"
            limit = (f"more than one of five clearing {cleared} means the "
                     "complex confidence filter does not tell a designed "
                     "binder from a shuffle of it, and the complex arm fails "
                     "as a screen whatever the designs scored")
        report["decoy"] = {
            "registered_limit": limit,
            "measures": measures,
            "scrambles_scored": len(rows),
            "scrambles_clearing_the_filter": clearing,
            "filter_discriminates": bool(clearing <= 1),
            "correspondence": "positional, not aligned - see scramble_consistency",
        }
        if len(rows) != registered_n:
            report["decoy"]["caveat"] = (
                f"the limit was registered for {registered_n} decoys and "
                f"{len(rows)} were scored; read it as a rate, not as a count")

    for key in ("r_rmsd_vs_binder_residues", "r_plddt_vs_binder_residues"):
        value = report["confounder"][key]
        report["confounder"][f"{key}_pass"] = (
            None if value is None
            else abs(value) < crit["max_abs_confounder_correlation"])

    (published / f"folds_{mode}.json").write_text(json.dumps(report, indent=2))
    if rows:
        with (published / f"folds_{mode}.csv").open("w", newline="") as fh:
            writer = csv.DictWriter(fh, fieldnames=_csv_fieldnames(rows))
            writer.writeheader()
            writer.writerows(rows)
    return report


def complex_slate(spec_path: str | Path, *, mode: str = "monomer") -> dict:
    """Which designs the complex arm folds, by the rule registered in the file.

    WHY THIS IS NOT `survivors`. Campaign 4 gated its complex arm on designs
    clearing every geometry threshold AND the monomer filter. Zero designs
    cleared the geometry thresholds - exactly as that campaign had predicted in
    advance - so the complex arm would have folded nothing even if its target
    control had passed. A measurement behind a gate expected to be empty is not
    a measurement, so campaign 5 registers three parts instead, and this
    function is that rule:

      survivors  every design clearing all three geometry thresholds and the
                 monomer filter, folded first. Still expected to be empty.
      best       the `fold.complex_slate.best` designs with the highest
                 specificity among those whose sequence folds. SELECTED on
                 specificity, which the complex arm then re-measures, so its
                 numbers describe the best designs and not the population.
      random     `fold.complex_slate.random` designs drawn by the registered
                 seed from the same eligible set, with no reference to any
                 score. This is the unbiased arm.

    The three are returned separately and must be reported separately. A
    design can appear in only one of them: survivors take precedence, then
    best, then random, so pooling them by accident is not possible.

    Eligibility is the monomer filter alone. One sequence per design is enough,
    and the one kept is the design's best-folding sequence.
    """
    spec_path = Path(spec_path)
    root = spec_path.parent
    spec = yaml.safe_load(spec_path.read_text())
    slate_spec = (spec.get("fold") or {}).get("complex_slate")
    if not slate_spec:
        raise FoldError(
            "this campaign registers no fold.complex_slate. Campaign 4's rule "
            "is `survivors`; do not invent a slate for a campaign that did not "
            "register one.")

    published = root / "published"
    geometry_path = published / "designs.json"
    folds_path = published / f"folds_{mode}.json"
    for path in (geometry_path, folds_path):
        if not path.is_file():
            raise FoldError(f"{path} is missing; score that arm first")

    geometry = json.loads(geometry_path.read_text())
    folds = json.loads(folds_path.read_text())
    by_backbone = {design_stem(d["design"]): d for d in geometry["designs"]}
    passing_backbones = {k for k, d in by_backbone.items() if d["passes"]}

    # One entry per DESIGN (one sequence), keeping the best-folding sequence of
    # each. Several sequences of one backbone would be several copies of the
    # same geometry in the slate.
    best_sequence: dict[str, dict] = {}
    for row in folds["predictions"]:
        if not row.get("folds"):
            continue
        prior = best_sequence.get(row["design"])
        if prior is None or row["self_consistency_rmsd_A"] < prior["self_consistency_rmsd_A"]:
            best_sequence[row["design"]] = row

    eligible = []
    for name, row in best_sequence.items():
        backbone = row["backbone"]
        geom = by_backbone.get(backbone)
        if geom is None:
            raise FoldError(
                f"{name} folds on backbone {backbone}, which is not in "
                "designs.json. The geometry and fold arms disagree about which "
                "designs exist.")
        eligible.append({"design": name, "backbone": backbone,
                         "self_consistency_rmsd_A": row["self_consistency_rmsd_A"],
                         "specificity": geom["specificity"],
                         "coverage_A2": geom["coverage_A2"],
                         "clashes_full_structure": geom["clashes_full_structure"],
                         "passes_geometry": bool(geom["passes"])})

    # PER ARM, where the campaign registers arms and asks for it. A slate drawn
    # from the pooled eligible set would be filled by whichever arm happened to
    # fold better, and the complex arm's 32 folds would then describe one arm
    # of a two-arm comparison. dq8-binder-exposed registers
    # fold.complex_slate.per_arm for that reason; campaigns without it keep the
    # pooled behaviour they published under.
    arms = [a["id"] for a in (spec["design"].get("arms") or [])]
    per_arm = bool(slate_spec.get("per_arm")) and bool(arms)
    if per_arm:
        for e in eligible:
            arm = next((a for a in arms
                        if e["design"].startswith(f"designs_{spec['name']}-{a}_")), None)
            if arm is None:
                raise FoldError(
                    f"{e['design']} belongs to no registered arm, so a per-arm "
                    "slate cannot be drawn. The geometry arm rejects such a "
                    "design; this one reached the fold arm, which means the "
                    "two disagree about which designs exist.")
            e["arm"] = arm

    def draw(pool: list[dict], n_best: int, n_random: int, seed: int):
        taken: set[str] = set()
        survivors = sorted((e for e in pool if e["backbone"] in passing_backbones),
                           key=lambda e: e["design"])
        taken.update(e["design"] for e in survivors)
        ranked = sorted((e for e in pool if e["design"] not in taken),
                        key=lambda e: (-e["specificity"], e["design"]))
        best = ranked[:n_best]
        taken.update(e["design"] for e in best)
        remaining = sorted(e["design"] for e in pool if e["design"] not in taken)
        drawn = _seeded_order(remaining, seed)[:n_random]
        chosen = set(drawn)
        random_rows = [e for e in pool if e["design"] in chosen]
        random_rows.sort(key=lambda e: drawn.index(e["design"]))
        return survivors, best, random_rows

    n_best = int(slate_spec["best"])
    n_random = int(slate_spec["random"])
    seed = int(spec["fold"]["seed"])
    if per_arm:
        survivor_rows, best_rows, random_rows = [], [], []
        # A seed per arm, derived from the registered one, so the two arms are
        # not handed the same draw of a differently ordered pool.
        for offset, arm in enumerate(arms):
            pool = [e for e in eligible if e["arm"] == arm]
            s, b, r = draw(pool, n_best, n_random, seed + offset)
            survivor_rows += s
            best_rows += b
            random_rows += r
    else:
        survivor_rows, best_rows, random_rows = draw(
            eligible, n_best, n_random, seed)

    want_best = n_best * (len(arms) if per_arm else 1)
    want_random = n_random * (len(arms) if per_arm else 1)

    return {
        "campaign_id": _registered(root, spec)["campaign_id"],
        "eligible": len(eligible),
        "per_arm": per_arm,
        "arms": arms if per_arm else None,
        "eligible_per_arm": ({a: sum(1 for e in eligible if e["arm"] == a)
                              for a in arms} if per_arm else None),
        "backbones_passing_geometry": len(passing_backbones),
        "survivors": survivor_rows,
        "best": best_rows,
        "random": random_rows,
        "order": ([e["design"] for e in survivor_rows]
                  + [e["design"] for e in best_rows]
                  + [e["design"] for e in random_rows]),
        "ranking": slate_spec.get("ranking"),
        "registered_best": n_best,
        "registered_random": n_random,
        "registered_best_total": want_best,
        "registered_random_total": want_random,
        # If there are not enough eligible designs to fill both, say so here
        # rather than leaving a reader to infer it from two list lengths. An
        # empty random slate means H4 cannot be tested at all, which is a
        # reportable condition and not a quiet zero.
        "short_of_the_registered_best": max(0, want_best - len(best_rows)),
        "short_of_the_registered_random": max(0, want_random - len(random_rows)),
        "random_slate_is_empty": not random_rows,
        "note": ("The best slate is selected on specificity and the random "
                 "slate is not. Report them separately; they do not answer the "
                 "same question and pooling them would turn a selected sample "
                 "into a claim about the population."),
    }


def complex_arm_report(spec_path: str | Path) -> dict:
    """The complex arm's result, with the two slates kept apart, and H4.

    Three registered things live here and nowhere else:

      - the best slate and the random slate are reported SEPARATELY. The best
        slate is selected on specificity, which this arm re-measures, so
        pooling the two would turn a selected sample into a claim about the
        population.
      - H4: fewer than half of the RANDOM slate clears both ipTM and the
        interface PAE. Tested on the random slate only, for the same reason.
      - whether the arm is interpretable at all. The target control decides
        that, and a campaign whose control refused the arm must report the
        criteria as NOT APPLIED rather than apply them with a caveat.
    """
    spec_path = Path(spec_path)
    root = spec_path.parent
    spec = yaml.safe_load(spec_path.read_text())
    registered = _registered(root, spec)
    folds_path = root / "published" / "folds_complex.json"
    if not folds_path.is_file():
        raise FoldError(f"{folds_path} is missing; score the complex arm first")

    crit = spec["pass_criteria"]
    slate = complex_slate(spec_path)
    folds = json.loads(folds_path.read_text())
    by_design = {r["design"]: r for r in folds["predictions"]}

    def arm(rows: list[dict], label: str) -> dict:
        scored = [by_design[e["design"]] for e in rows
                  if e["design"] in by_design]
        missing = [e["design"] for e in rows if e["design"] not in by_design]
        confident = [r for r in scored if r.get("confident_interface")]
        geometry = [r for r in scored
                    if r.get("predicted_complex_clears_geometry")]
        placements = [r["predicted_frame_rmsd_A"] for r in scored
                      if r.get("predicted_frame_rmsd_A") is not None]
        return {
            "slate": label,
            "designs_in_the_slate": len(rows),
            "scored": len(scored),
            "not_predicted": missing,
            # The count under the campaign's registered interface criterion,
            # plus each half on its own. Campaign 5 reported only the
            # conjunction and its decoy passed on the strength of one half
            # (5 of 5 shuffles cleared ipTM, 0 of 5 cleared interface PAE), so
            # a single number here hid which metric was doing the work.
            "clearing_the_interface_criterion": len(confident),
            "interface_criterion": crit.get("interface_criterion", "both"),
            "clearing_iptm": sum(1 for r in scored if r.get("iptm_ok")),
            "clearing_interface_pae": sum(
                1 for r in scored if r.get("interface_pae_ok")),
            # Kept under its old name as well: campaign 5's published
            # complex_arm.json carries it and must keep reproducing.
            "clearing_iptm_and_interface_pae": sum(
                1 for r in scored
                if r.get("iptm_ok") and r.get("interface_pae_ok")),
            "predicted_complex_clearing_geometry": len(geometry),
            # Without this, a slate whose geometry was never applied reads as
            # "0 cleared geometry", which is a different statement from "the
            # criterion was not applied to any of them".
            "geometry_not_applied": sum(
                1 for r in scored if r.get("geometry_not_applied")),
            "passing_every_criterion": sum(1 for r in scored if r["folds"]),
            "median_predicted_coverage_A2": _median(
                [r["predicted_coverage_A2"] for r in scored], 1),
            "median_predicted_specificity": _median(
                [r["predicted_specificity"] for r in scored], 4),
            "median_predicted_off_footprint_A2": _median(
                [r["predicted_off_footprint_A2"] for r in scored], 1),
            "median_target_recovery_rmsd_A": _median(placements, 3),
            "designs": [r["design"] for r in scored],
        }

    report = {
        "campaign_id": registered["campaign_id"],
        "survivors": arm(slate["survivors"], "survivors"),
        "best": arm(slate["best"], "best (selected on specificity)"),
        "random": arm(slate["random"], "random (seeded, unselected)"),
        "selection_note": slate["note"],
    }

    h4 = (spec.get("hypotheses") or {}).get("H4_most_complexes_are_not_confident")
    if h4:
        random_arm = report["random"]
        n = random_arm["scored"]
        confident = random_arm["clearing_the_interface_criterion"]
        result = {
            "prediction": h4["prediction"],
            "tested_on": "the random slate only",
            "scored": n,
            "clearing_both": confident,
            "proportion": round(confident / n, 4) if n else None,
            "registered_threshold": 0.5,
            "basis": h4.get("basis"),
            "if_contradicted": h4.get("if_contradicted"),
        }
        if n == 0:
            result["supported"] = None
            result["note"] = (
                "the random slate is empty, so H4 could not be tested. This is "
                "not a zero: nothing was measured.")
        else:
            result["supported"] = bool(confident / n < 0.5)
        report["H4_most_complexes_are_not_confident"] = result

    (root / "published" / "complex_arm.json").write_text(
        json.dumps(report, indent=2))
    return report


def _median(values: list, digits: int):
    clean = [v for v in values if v is not None]
    if not clean:
        return None
    return round(float(np.median(clean)), digits)


def cut_slate(slate: dict, budget: int, *, floor: int = 5) -> dict:
    """Shrink a slate to `budget` complexes in the registered cut order.

    Registered order: the best slate is cut first, then the random slate,
    neither below `floor`, and survivors are never cut - a design that cleared
    every geometry threshold is the whole point of the arm. If the floors
    together do not fit, the caller is told to report the complex arm as NOT
    RUN rather than run it partially, because a three-design slate answers
    nothing and would be quoted as though it had.
    """
    survivors = list(slate["survivors"])
    best = list(slate["best"])
    random_rows = list(slate["random"])
    floor_best = min(floor, len(best))
    floor_random = min(floor, len(random_rows))

    if budget < len(survivors) + floor_best + floor_random:
        return {"fits": False, "survivors": survivors, "best": [], "random": [],
                "order": [], "budget": budget,
                "minimum_needed": len(survivors) + floor_best + floor_random,
                "verdict": ("THE COMPLEX ARM IS NOT RUN. The budget does not "
                            "hold the registered floor of five best, five "
                            "random and every survivor.")}

    # Cut the best slate until the whole thing fits, but not below its floor:
    # `budget - survivors - the FULL random slate` is how much room the best
    # slate has while the random slate is still whole.
    keep_best = min(len(best),
                    max(floor_best, budget - len(survivors) - len(random_rows)))
    best = best[:keep_best]
    keep_random = min(len(random_rows), budget - len(survivors) - len(best))
    random_rows = random_rows[:keep_random]
    return {"fits": True, "survivors": survivors, "best": best,
            "random": random_rows, "budget": budget,
            "order": ([e["design"] for e in survivors]
                      + [e["design"] for e in best]
                      + [e["design"] for e in random_rows]),
            "cut_best": len(slate["best"]) - len(best),
            "cut_random": len(slate["random"]) - len(random_rows),
            "verdict": "within budget"}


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
                          cache: str | Path | None = None,
                          mode: str = "monomer",
                          msa_dir: str | Path | None = None) -> dict:
    """Input JSON for the scramble decoy control.

    `mode="monomer"` is campaign 4's decoy: a shuffled binder folded alone and
    compared with the backbone it was shuffled from. It passed - shuffles at a
    median 14.17 A against the designs' 0.94 A - and it is the only decoy this
    project has ever run that did not break the arm it tested.

    `mode="complex"` is new in campaign 5 and is the control that matters most
    there. A shuffled binder is folded WITH the target, through the complex
    path and with the same alignments, and its ipTM and interface PAE are
    compared with the designs'. If a shuffle scores as confidently as a design,
    then a confident complex means "two chains were given to the model" and not
    "these two chains bind". The complex arm would then be the fourth bulk-property
    screen in this project rather than the fix for the third. Nothing here has
    ever tested that: campaign 4's decoy covered the monomer arm only.

    The scramble seed is `fold.seed + offset`, the same for both modes, so a
    design scrambled for the monomer decoy and for the complex decoy gets the
    SAME shuffled sequence when it holds the same place in the seeded order.
    """
    if mode not in ("monomer", "complex"):
        raise FoldError(f"mode must be monomer or complex, not {mode!r}")
    spec_path = Path(spec_path)
    spec = yaml.safe_load(spec_path.read_text())
    root = spec_path.parent
    _registered(root, spec)
    seed = int(spec["fold"]["seed"])

    cache_dir = Path(cache) if cache else root / "_work" / "structures"
    ref_path = F.fetch(spec["reference"]["pdb_id"], cache_dir)
    ref_by = S.by_chain(S.parse_pdb(ref_path.read_text()))
    kept = _groove_residues(ref_by, spec)
    ref_complex = [r for rs in kept.values() for r in rs]

    alignments: dict[str, str] = {}
    if msa_dir is not None:
        if mode != "complex":
            raise FoldError(
                "msa_dir is only for the complex decoy. The monomer decoy "
                "folds a shuffled binder alone and has no target to align.")
        for ref_chain in kept:
            candidate = Path(msa_dir) / f"{ref_chain}.a3m"
            if candidate.is_file():
                alignments[ref_chain] = str(candidate.resolve())
        if not alignments:
            raise FoldError(
                f"msa_dir {msa_dir} holds no alignment for any target chain. "
                "The complex decoy must be folded through the SAME path as the "
                "designs, alignments included, or it is not a control on that "
                "path; run scripts/fetch_msas.py first.")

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
        components = [{"seq": scramble(got["sequence"], seed + offset),
                       "chain_id": "A", "chain_type": POLYPEPTIDE_L}]
        if mode == "complex":
            for letter, (ref_chain, residues) in zip("BCD", kept.items()):
                component = {"seq": S.sequence(residues), "chain_id": letter,
                             "chain_type": POLYPEPTIDE_L}
                if ref_chain in alignments:
                    component["msa_path"] = alignments[ref_chain]
                components.append(component)
        suffix = "scramble" if mode == "monomer" else "scramble_complex"
        entries.append({"name": f"{name}__{suffix}", "components": components})
    if not entries:
        raise FoldError(f"no sequences to scramble in {seq_dir}")
    out_path = Path(out_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(entries, indent=2))
    return {"written": len(entries), "order_seed": seed, "path": str(out_path),
            "mode": mode, "alignments": alignments,
            "chains_without_an_alignment": [c for c in kept
                                            if c not in alignments]}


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
