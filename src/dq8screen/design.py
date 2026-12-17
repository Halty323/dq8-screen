"""Track B, campaign 3: prepare a design run, and score what comes back.

This module is the two ends of a pipeline whose middle runs somewhere else.
RFdiffusion3 needs a CUDA GPU and this container has none, so the design step
runs on a rented machine. What has to be right, and what can be tested here, is
everything either side of it:

  design-prepare   writes the target, the contig and the hotspots, so the
                   remote run is defined by this repository and not by whatever
                   was typed into a terminal at the time
  design-score     maps each returned design back into the reference frame and
                   scores it on the objective registered in dq8-cover-objective

The mapping is the part worth being careful about. RFdiffusion3 relabels
chains: a contig of "100,/0,A1-84,/0,B1-95,/0,C1-14" comes back with the binder
as chain A and the target as B, C, D. Scoring a design against footprint labels
that no longer refer to the same residues would produce numbers that look fine
and mean nothing, which is the same class of error as the residue-numbering
trap in dq8-tcr-footprint. So nothing here trusts a chain letter. Each returned
structure is matched to the reference by sequence, superposed onto it, and the
superposition RMSD is checked before any score is reported.
"""

from __future__ import annotations

import csv
import hashlib
import json
from pathlib import Path

import numpy as np
import yaml

from . import footprint as F
from . import structure as S
from .structure import Residue


class DesignError(RuntimeError):
    pass


# ------------------------------------------------------------ preparation

def _groove_residues(ref_by: dict, spec: dict) -> dict[str, list[Residue]]:
    g = {k: tuple(v) for k, v in spec["reference"]["groove_domains"].items()}
    a, b, c = (spec["reference"]["alpha_chain"], spec["reference"]["beta_chain"],
               spec["reference"]["peptide_chain"])
    return {
        a: [r for r in ref_by[a] if F._in_range(r.resid, *g["alpha1"])],
        b: [r for r in ref_by[b] if F._in_range(r.resid, *g["beta1"])],
        c: list(ref_by[c]),
    }


def _contig_segment(chain: str, residues: list[Residue]) -> str:
    """`A1-84`. The target is written renumbered from 1 (see `prepare`), so a
    contig in the reference's own numbering would name residues the file given
    to RFdiffusion3 does not contain."""
    return f"{chain}1-{len(residues)}"


def _renumbered_target(kept: dict[str, list[Residue]], ref_text: str) -> dict:
    """Write the trimmed target renumbered 1..N per chain, with a mapping back.

    It would read better in the reference's own numbering, and that is what
    this used to do. RFdiffusion3 refuses it. 1JK8 numbers two residues A9 and
    A9A, and rfd3 tokenises strictly one residue per residue number, asserting
    it; left in, the run dies inside a DataLoader worker with "Mismatch in
    number of residues: expected 1, got 2" - after the model is loaded and the
    GPU is billing. Insertion codes are ordinary in crystallographic numbering,
    so strip them here rather than hope the next structure has none.

    Nothing is moved or dropped, and this numbering never reaches a result:
    scoring puts each returned design back into the reference frame by sequence
    alignment and Kabsch, neither of which reads a residue number.
    """
    mapping: dict[str, dict[str, int]] = {}
    lines: list[str] = []
    for chain, residues in kept.items():
        chain_map = {r.resid: i for i, r in enumerate(residues, start=1)}
        if len(chain_map) != len(residues):
            raise DesignError(f"chain {chain} has duplicate residue labels")
        mapping[chain] = chain_map
        for line in ref_text.splitlines():
            if not line.startswith("ATOM") or len(line) < 54:
                continue
            if line[21] != chain:
                continue
            new_num = chain_map.get(line[22:27].strip())
            if new_num is None:
                continue
            # cols 23-26 hold the residue number, col 27 the insertion code.
            lines.append(f"{line[:22]}{new_num:>4} {line[27:]}")
        lines.append(f"TER   {'':>5}      {'':>3} {chain}")
    return {"text": "\n".join(lines) + "\nEND\n", "mapping": mapping}


def prepare(spec_path: str | Path, *, cache: str | Path | None = None) -> dict:
    """Write everything the remote design run needs, and register the campaign.

    The design target is the groove domains and the peptide only. The Ig-like
    domains underneath carry no part of the TCR footprint and would add about
    280 residues to every diffusion step for nothing. They are NOT discarded:
    design-score checks every returned design against the full structure for
    clashes, so a binder that would collide with the lower domains is caught
    even though the designer never saw them.
    """
    spec_path = Path(spec_path)
    root = spec_path.parent
    spec = yaml.safe_load(spec_path.read_text())
    digest = hashlib.sha256(F._canonical(spec).encode()).hexdigest()
    campaign_id = f"{spec['name']}-{digest[:12]}"

    published = root / "published"
    published.mkdir(parents=True, exist_ok=True)
    reg = published / "campaign.registered.json"
    if reg.exists():
        prior = json.loads(reg.read_text())
        if prior["definition_sha256"] != digest:
            raise DesignError(
                "campaign.yaml has changed since registration.\n"
                f"  registered: {prior['campaign_id']}\n"
                f"  current:    {campaign_id}\n"
                "A campaign is append-only. Copy the directory and register "
                "the change as a new campaign.")
    else:
        reg.write_text(json.dumps({"campaign_id": campaign_id,
                                   "definition_sha256": digest,
                                   "definition": spec}, indent=2, sort_keys=True))

    fp_path = Path(spec["inherits"]["footprint_file"])
    fp = json.loads(fp_path.read_text())
    if fp.get("campaign_id") != spec["inherits"]["footprint_campaign_id"]:
        raise DesignError(
            f"footprint was published by {fp.get('campaign_id')}, but this "
            f"campaign is pinned to {spec['inherits']['footprint_campaign_id']}")

    work = root / "_work"
    work.mkdir(parents=True, exist_ok=True)
    cache_dir = Path(cache) if cache else work / "structures"
    ref_path = F.fetch(spec["reference"]["pdb_id"], cache_dir)
    ref_text = ref_path.read_text()
    ref_by = S.by_chain(S.parse_pdb(ref_text))
    kept = _groove_residues(ref_by, spec)

    target = _renumbered_target(kept, ref_text)
    renumber = target["mapping"]
    target_pdb = work / "target.pdb"
    target_pdb.write_text(target["text"])

    # Hotspots: the consensus footprint, in the renumbered target's labels.
    hotspots = []
    for label in fp["residues"]:
        chain, resid, _ = label.split("/")
        new_num = renumber.get(chain, {}).get(resid)
        if new_num is None:
            raise DesignError(
                f"footprint residue {label} is not in the design target; "
                "the groove domains and the footprint disagree")
        hotspots.append(f"{chain}{new_num}")
    contig_target = ",/0,".join(_contig_segment(ch, rs) for ch, rs in kept.items())

    d = spec["design"]
    lo, hi = d["binder_length_range"]
    base_entry = {
        "input": str(d.get("remote_target_path", "target.pdb")),
        "contig": f"{lo}-{hi},/0,{contig_target}",
        "select_hotspots": ",".join(hotspots),
        "infer_ori_strategy": "hotspots",
    }
    designs = {spec["name"]: dict(base_entry)}
    (work / "designs.json").write_text(json.dumps(designs, indent=2))

    # Arms, if this campaign has any. One rfd3 inputs file per arm, written
    # beside the single-arm file rather than instead of it, so a campaign
    # without arms produces exactly the bytes it always did.
    arms = resolve_arms(spec, renumber, hotspots, root=root)
    for arm in arms:
        entry = dict(base_entry)
        if arm["select_exposed"]:
            entry["select_exposed"] = ",".join(arm["select_exposed"])
        (work / f"designs.{arm['id']}.json").write_text(
            json.dumps({f"{spec['name']}-{arm['id']}": entry}, indent=2))

    manifest = {
        "campaign_id": campaign_id,
        "definition_sha256": digest,
        "reference_pdb": spec["reference"]["pdb_id"],
        "reference_sha256": hashlib.sha256(ref_text.encode()).hexdigest(),
        "target_pdb_sha256": hashlib.sha256(target_pdb.read_bytes()).hexdigest(),
        "target_residues": {ch: len(rs) for ch, rs in kept.items()},
        "target_residue_total": sum(len(rs) for rs in kept.values()),
        "tokens_at_max_binder": sum(len(rs) for rs in kept.values()) + hi,
        "contig": designs[spec["name"]]["contig"],
        "hotspots": hotspots,
        "footprint_campaign_id": fp.get("campaign_id"),
        "thresholds": spec["pass_criteria"],
    }
    if arms:
        manifest["arms"] = [
            {"id": a["id"], "backbones": a["backbones"], "seed": a["seed"],
             "n_batches": a["n_batches"],
             "select_exposed": a["select_exposed"],
             "inputs_file": f"designs.{a['id']}.json",
             "design_name": f"{spec['name']}-{a['id']}"}
            for a in arms]
    (published / "prepared.json").write_text(json.dumps(manifest, indent=2))
    return manifest


def FO_csv_fieldnames(rows: list[dict]) -> list[str]:
    """Every column any row has, in first-seen order. See fold._csv_fieldnames:
    the same fault applies here, because a two-arm campaign's rows carry an
    `arm` key and a rejected design's do not."""
    from .fold import _csv_fieldnames
    return _csv_fieldnames(rows)


def _arm_summary(crit: dict, rows: list[dict]) -> dict:
    """One arm's numbers, in the same shape for both arms so they can be read
    side by side without arithmetic."""
    floor = float(crit["min_coverage_A2"])
    def med(field):
        vals = [r[field] for r in rows if r.get(field) is not None]
        return round(float(np.median(vals)), 3) if vals else None
    return {
        "designs": len(rows),
        "clearing_coverage": sum(1 for r in rows if r["coverage_A2"] >= floor),
        "clearing_specificity": sum(
            1 for r in rows if r["specificity"] >= float(crit["min_specificity"])),
        "zero_clashes": sum(
            1 for r in rows
            if r["clashes_full_structure"] <= int(crit["max_hard_clashes"])),
        "passing": sum(1 for r in rows if r["passes"]),
        "median_coverage_A2": med("coverage_A2"),
        "median_specificity": med("specificity"),
        "median_off_footprint_A2": med("off_footprint_A2"),
        "median_spill_on_registered_residues_A2":
            med("spill_on_registered_residues_A2"),
        "median_spill_off_registered_residues_A2":
            med("spill_off_registered_residues_A2"),
        "median_binder_residues": med("binder_residues"),
    }


def _arm_report(spec: dict, crit: dict, rows: list[dict],
                hypotheses: dict) -> dict:
    """The two-arm comparison: summaries, the A/B interpretability control,
    then the registered hypotheses.

    The control is computed and reported BEFORE the hypotheses, and its verdict
    is attached to each of them, because a run-to-run difference as large as
    the treatment makes every p-value below it unreadable. Campaigns 4 and 5
    both compared across runs with nothing like this, and campaign 5's two flat
    results are exactly the case where it would have mattered.
    """
    from . import fold as FO
    out: dict = {}
    by_arm: dict[str, list[dict]] = {}
    for r in rows:
        by_arm.setdefault(r["arm"], []).append(r)
    out["arms"] = {arm: _arm_summary(crit, rs) for arm, rs in sorted(by_arm.items())}

    arm_ids = [a["id"] for a in spec["design"]["arms"]]
    treatment, control = arm_ids[-1], arm_ids[0]
    here = by_arm.get(treatment, [])
    there = by_arm.get(control, [])

    # ---- the control that can declare the whole comparison uninterpretable
    pin = spec.get("ab_interpretability_pin")
    ab = {"treatment_arm": treatment, "control_arm": control}
    if pin and there and len(there) > 2:
        prior, provenance = _comparison_values(
            {"comparison_from_published": pin}, pin["field"])
        field = pin["field"]
        run_to_run = FO.mann_whitney_u([r[field] for r in there], prior,
                                       alternative="two-sided")
        treat = (FO.mann_whitney_u([r[field] for r in here],
                                   [r[field] for r in there],
                                   alternative="two-sided")
                 if here and len(here) > 2 else None)
        ab.update({
            "field": field,
            "comparison_provenance": provenance,
            "run_to_run_effect": run_to_run["rank_biserial"],
            "run_to_run_p": run_to_run["p"],
            "treatment_effect": None if treat is None else treat["rank_biserial"],
            "treatment_p": None if treat is None else treat["p"],
            "note": spec.get("controls", {}).get("ab_interpretability"),
        })
        if treat is None:
            ab["interpretable"] = None
        else:
            ab["interpretable"] = bool(
                abs(run_to_run["rank_biserial"]) < abs(treat["rank_biserial"]))
            ab["verdict"] = (
                "interpretable: the difference between the arms is larger than "
                "the difference between this run's control arm and the pinned "
                "earlier run of the same conditioning"
                if ab["interpretable"] else
                "UNINTERPRETABLE: run-to-run variation in the control arm is "
                "at least as large as the difference between the arms, so no "
                "hypothesis below is read as supported, whatever its p-value")
    out["ab_interpretability"] = ab
    readable = ab.get("interpretable")

    def finish(result: dict, h: dict) -> dict:
        """Mark a hypothesis supported only if the A/B is readable at all."""
        nominal = bool(result["p"] < 0.05)
        result.update({
            "prediction": h["prediction"],
            "alpha": 0.05,
            "supported_nominally": nominal,
            "supported": bool(nominal and readable is not False),
            "ab_interpretable": readable,
        })
        for key in ("basis", "caveat", "why_this_is_registered",
                    "if_unsupported"):
            if h.get(key):
                result[key] = h[key]
        return result

    specs = [
        ("H1_exposed_conditioning_reduces_targeted_spill",
         "spill_on_registered_residues_A2", "less"),
        ("H2_exposed_conditioning_raises_specificity", "specificity", "greater"),
        ("H4_the_spill_is_moved_not_removed",
         "spill_off_registered_residues_A2", "greater"),
    ]
    for name, field, alternative in specs:
        h = hypotheses.get(name)
        if not h or len(here) < 3 or len(there) < 3:
            continue
        if h.get("field") != field or list(h.get("arms") or []) != [treatment, control]:
            raise DesignError(
                f"{name} registers field {h.get('field')!r} and arms "
                f"{h.get('arms')}, but the code tests {field!r} on "
                f"[{treatment}, {control}]. A hypothesis and the code applying "
                "it must agree before the campaign runs.")
        result = FO.mann_whitney_u([r[field] for r in here],
                                   [r[field] for r in there],
                                   alternative=alternative)
        result[f"median_{treatment}"] = round(
            float(np.median([r[field] for r in here])), 3)
        result[f"median_{control}"] = round(
            float(np.median([r[field] for r in there])), 3)
        out[name] = finish(result, h)

    h3 = hypotheses.get("H3_exposed_conditioning_costs_coverage")
    if h3 and here and there:
        floor = float(crit["min_coverage_A2"])
        a = sum(1 for r in here if r["coverage_A2"] >= floor)
        c = sum(1 for r in there if r["coverage_A2"] >= floor)
        result = FO.fisher_exact_less(a, len(here) - a, c, len(there) - c)
        result.update({
            "coverage_floor_A2": floor,
            f"clearing_{treatment}": a, f"n_{treatment}": len(here),
            f"clearing_{control}": c, f"n_{control}": len(there),
        })
        out["H3_exposed_conditioning_costs_coverage"] = finish(result, h3)
    return out


# --------------------------------------------------------------- the arms

def spill_residues_from_source(spec: dict, *, root: Path | None = None
                               ) -> tuple[list[str], dict]:
    """Re-derive the registered spill residues from the file they came from.

    The one variable dq8-binder-exposed changes is a list of eight residue
    labels. A list that could drift from the measurement it was read off would
    make the campaign condition on something no longer written down, so the
    list in campaign.yaml is checked against the source twice over: the source
    must hash to the registered sha256, and the registered selection rule must
    reproduce the list from it. Either one alone would be weaker - a hash says
    the file has not changed but not that the list follows from it, and a
    re-derivation says the list follows from a file but not which file.
    """
    d = spec["design"]
    src = Path(d["spill_source"])
    if root is not None and not src.is_absolute() and not src.exists():
        src = Path(root) / src
    if not src.exists():
        raise DesignError(f"spill source {d['spill_source']} is missing")
    raw = src.read_bytes()
    got = hashlib.sha256(raw).hexdigest()
    if got != d["spill_source_sha256"]:
        raise DesignError(
            f"{d['spill_source']} hashes to {got}, but this campaign is "
            f"pinned to {d['spill_source_sha256']}. The residues the exposed "
            "arm conditions on were measured from that exact file.")
    report = json.loads(raw)
    share = float(str(d["spill_selection_rule"]).split("least ")[1].split("%")[0]) / 100
    derived = [e["residue"] for e in report["spill_ranked"]
               if e["share_of_all_spill"] >= share]
    registered = list(d["spill_residues"])
    if sorted(derived) != sorted(registered):
        raise DesignError(
            "the registered spill residues do not reproduce from "
            f"{d['spill_source']} under the registered rule.\n"
            f"  registered: {sorted(registered)}\n"
            f"  derived:    {sorted(derived)}")
    return registered, report


def resolve_arms(spec: dict, renumber: dict, hotspots: list[str], *,
                 root: Path | None = None) -> list[dict]:
    """The campaign's arms, with each one's exposed selection resolved.

    Returns [] for a campaign with no arms, which is every campaign before
    dq8-binder-exposed.
    """
    arms = spec["design"].get("arms")
    if not arms:
        return []
    exposed_labels: list[str] = []
    if any(a.get("select_exposed") for a in arms):
        residues, _ = spill_residues_from_source(spec, root=root)
        for label in residues:
            chain, resid, _ = label.split("/")
            new_num = renumber.get(chain, {}).get(resid)
            if new_num is None:
                raise DesignError(
                    f"spill residue {label} is not in the design target")
            exposed_labels.append(f"{chain}{new_num}")
        # The renumbered line is registered too, because it is what actually
        # reaches rfd3 and 1JK8's numbering does not survive the trip: chain B
        # shifts by two and chain A does not shift at all, because 1JK8
        # numbers both A9 and A9A and the insertion code cancels the offset.
        want = [s.strip() for s in
                str(spec["design"]["spill_residues_renumbered"]).split(",")]
        if sorted(exposed_labels) != sorted(want):
            raise DesignError(
                "the renumbered spill residues registered in campaign.yaml do "
                f"not match the target's numbering.\n  registered: {want}\n"
                f"  computed:   {exposed_labels}")
        clash = sorted(set(exposed_labels) & set(hotspots))
        if clash:
            raise DesignError(
                f"these residues are both a hotspot and marked exposed: "
                f"{clash}. Telling rfd3 to contact a residue and to leave it "
                "solvent-exposed is a contradiction it would resolve silently.")
    out = []
    for a in arms:
        if a.get("select_exposed") and a["select_exposed"] != "registered_spill_residues":
            raise DesignError(
                f"arm {a['id']}: select_exposed must be null or "
                f"'registered_spill_residues', not {a['select_exposed']!r}")
        out.append({
            "id": a["id"],
            "backbones": int(a["backbones"]),
            "n_batches": int(a["n_batches"]),
            "seed": int(a["seed"]),
            "select_exposed": exposed_labels if a.get("select_exposed") else None,
        })
    total = sum(a["backbones"] for a in out)
    if total != int(spec["design"]["backbones"]):
        raise DesignError(
            f"the arms sum to {total} backbones but the campaign registers "
            f"{spec['design']['backbones']}")
    return out


# ---------------------------------------------------------------- mapping

def map_design(design_res: list[Residue], reference: list[Residue], *,
               min_match: int = 40, max_rmsd_A: float = 1.0,
               min_identity_fraction: float = 0.8) -> dict:
    """Find the target inside a design output and put it in the reference frame.

    Chain letters are ignored. Every chain of the returned structure is aligned
    against every reference chain; chains that match one become the target, and
    whatever is left over is the designed binder. The transform that best fits
    the matched target onto the reference is then applied to the binder.

    RFdiffusion3 holds the input motif fixed, so in practice the transform is
    close to the identity and the RMSD close to zero. Checking it anyway is the
    point: a large RMSD means the structure is not what this scoring assumes,
    and it is better to refuse than to report a confident wrong number.
    """
    ref_by = S.by_chain(reference)
    des_by = S.by_chain(design_res)
    ref_seqs = {ch: S.sequence(rs) for ch, rs in ref_by.items()}

    # Score every (design chain, reference chain) pair first, then assign
    # best-first. Assigning in design-chain order instead looks equivalent and
    # is not: a long designed chain picks up matches by chance against a short
    # reference chain, and if it is considered first it can claim that chain
    # and push the real target chain onto the wrong one. A global alignment of
    # a 431-residue chain against an 84-residue one returns tens of identical
    # positions purely by coincidence, which is well above any fixed count.
    #
    # Hence min_identity_fraction, applied to BOTH chains rather than to the
    # reference alone. One-sided is not enough, and the known-answer test
    # proves it: a 431-residue T cell receptor chain matches all 14 residues of
    # the insulin peptide by coincidence, scoring a perfect 1.00 against the
    # reference and tying with the real peptide. Requiring the matched region
    # to cover most of the design chain too says what is actually meant - that
    # these are the same molecule, not that one contains a lucky echo of the
    # other. The receptor scores 14/431 = 0.03 on its own side and is dropped.
    candidates = []
    for dch, drs in des_by.items():
        dseq = S.sequence(drs)
        for rch, rseq in ref_seqs.items():
            if not rseq or not dseq:
                continue
            matched = S.matched_pairs(dseq, rseq)
            if len(matched) < min(min_match, len(rseq)):
                continue
            if len(matched) < min_identity_fraction * len(rseq):
                continue
            if len(matched) < min_identity_fraction * len(dseq):
                continue
            candidates.append((len(matched), dch, rch, matched))
    candidates.sort(key=lambda c: -c[0])

    assigned: dict[str, str] = {}
    pairs: list[tuple[np.ndarray, np.ndarray]] = []
    for _, dch, rch, matched in candidates:
        if dch in assigned or rch in assigned.values():
            continue
        assigned[dch] = rch
        drs = des_by[dch]
        for di, ri in matched:
            if drs[di].ca is not None and ref_by[rch][ri].ca is not None:
                pairs.append((drs[di].ca, ref_by[rch][ri].ca))

    if not assigned:
        raise DesignError(
            "no chain of the design matches the reference target; the design "
            "cannot be placed in the reference frame")
    binder_chains = [ch for ch in des_by if ch not in assigned]
    if not binder_chains:
        raise DesignError("every chain matched the target; no binder was found")
    if len(pairs) < min_match:
        raise DesignError(
            f"only {len(pairs)} target correspondences; expected at least {min_match}")

    mobile = np.array([a for a, _ in pairs])
    target = np.array([b for _, b in pairs])
    r, t, rmsd = S.kabsch(mobile, target)
    if rmsd > max_rmsd_A:
        raise DesignError(
            f"target superposition RMSD {rmsd:.2f} A exceeds {max_rmsd_A} A. "
            "The design's target is not the one it was scored against; refusing "
            "to report a score.")
    binder = [x for ch in binder_chains for x in des_by[ch]]
    return {
        "binder": S.apply_transform(binder, r, t),
        "binder_residues": len(binder),
        "binder_chains": sorted(binder_chains),
        "target_chain_map": assigned,
        "target_correspondences": len(pairs),
        "rmsd_A": round(rmsd, 4),
    }


# ---------------------------------------------------------------- scoring

def _comparison_values(hypothesis: dict, field: str) -> tuple[list[float], dict]:
    """The numbers a registered hypothesis is tested against.

    Two forms are accepted, and both put the values inside the campaign hash:

      pilot_off_footprint_A2: [...]
          Written out in campaign.yaml. Campaign 4 used this for the pilot's
          ten, and it still works unchanged: that campaign's published report
          must keep reproducing to the last digit.

      comparison_from_published: {file, sha256, field}
          The published results of an earlier campaign, pinned by content hash.
          For a hundred values this is the stronger provenance, not the weaker:
          a hundred numbers transcribed by hand can be mistyped and a sha256
          cannot. The hash is verified here, so a comparison against a file
          that has since changed fails loudly instead of quietly comparing
          against something else.

    `field` is the default column to read, and a pinned hypothesis may name a
    different one.
    """
    if "pilot_off_footprint_A2" in hypothesis:
        values = [float(v) for v in hypothesis["pilot_off_footprint_A2"]]
        return values, {"form": "written into campaign.yaml",
                        "n": len(values)}

    pin = hypothesis.get("comparison_from_published")
    if not pin:
        raise DesignError(
            "a registered hypothesis needs its comparison values, either as "
            "pilot_off_footprint_A2 or as comparison_from_published")
    path = Path(pin["file"])
    if not path.is_file():
        raise DesignError(f"H-comparison file {path} is missing")
    raw = path.read_bytes()
    got = hashlib.sha256(raw).hexdigest()
    if got != pin["sha256"]:
        raise DesignError(
            f"{path} does not match the sha256 registered for it.\n"
            f"  registered: {pin['sha256']}\n"
            f"  on disk:    {got}\n"
            "The comparison this hypothesis was registered against has "
            "changed, so the test cannot be run as registered.")
    doc = json.loads(raw.decode())
    if pin.get("campaign_id") and doc.get("campaign_id") != pin["campaign_id"]:
        raise DesignError(
            f"{path} was published by {doc.get('campaign_id')}, but this "
            f"hypothesis is pinned to {pin['campaign_id']}")
    column = pin.get("field", field)
    try:
        values = [float(d[column]) for d in doc["designs"]]
    except KeyError as exc:
        raise DesignError(
            f"{path} has no column {column!r} to compare against") from exc
    return values, {"form": "pinned published file",
                    "file": str(path), "sha256": got,
                    "campaign_id": doc.get("campaign_id"),
                    "field": column, "n": len(values)}


def arm_markers(spec: dict) -> dict:
    """Map the marker that identifies an arm inside a design's file name to
    the arm id.

    RFdiffusion3 names an output `<input file stem>_<key>_<batch>_model_<k>`.
    Campaign 6 hands it ONE INPUT FILE PER ARM, so the stem differs between
    arms as well as the key: a baseline design is really called
    `designs.baseline_dq8-binder-exposed-baseline_12_model_3.cif.gz`.

    This matched `designs_<key>_` as a PREFIX until 17 Dec 2026, which matched
    nothing at all: the pod script's own per-arm count reported `0 of 75` and
    refused to go on, and had it not, every design would have been thrown out
    here as belonging to no arm - after the GPU had been paid for. The key is
    now matched as a whole underscore-delimited segment, which is the part of
    the name rfd3 actually fixes. Read off a real run's output, not
    constructed from what the inputs were called.
    """
    return {f"_{spec['name']}-{a['id']}_": a["id"]
            for a in (spec["design"].get("arms") or [])}


def arm_of(name: str, markers: dict):
    """The arm a design belongs to, or None if no marker or several match."""
    hits = sorted({arm for mark, arm in markers.items() if mark in name})
    return hits[0] if len(hits) == 1 else None


def score_designs(spec_path: str | Path, design_dir: str | Path, *,
                  cache: str | Path | None = None, publish: bool = True) -> dict:
    """Score every design in a directory against the registered objective.

    `publish=False` scores without writing published/designs.json. The
    known-answer control scores ONE spiked receptor through this function, and
    with publishing on it overwrote the campaign's published results with that
    single row - silently, and for the pilot campaign those results are the
    only copy of a run that cost real money and cannot be reproduced (no seed
    was registered). A control must not be able to overwrite the thing it is
    checking.
    """
    spec_path = Path(spec_path)
    root = spec_path.parent
    spec = yaml.safe_load(spec_path.read_text())
    digest = hashlib.sha256(F._canonical(spec).encode()).hexdigest()
    published = root / "published"
    reg = published / "campaign.registered.json"
    if not reg.exists():
        raise DesignError("campaign is not registered; run design-prepare first")
    if json.loads(reg.read_text())["definition_sha256"] != digest:
        raise DesignError(
            "campaign.yaml no longer matches its registration; results now "
            "would not belong to the published campaign")
    campaign_id = json.loads(reg.read_text())["campaign_id"]

    fp = json.loads(Path(spec["inherits"]["footprint_file"]).read_text())
    cache_dir = Path(cache) if cache else root / "_work" / "structures"
    ref_path = F.fetch(spec["reference"]["pdb_id"], cache_dir)
    ref_all = S.parse_pdb(ref_path.read_text())
    ref_by = S.by_chain(ref_all)
    kept = _groove_residues(ref_by, spec)
    # Exactly the complex dq8-cover-objective measured its thresholds on.
    ref_complex = [r for rs in kept.values() for r in rs]
    labels = [f"{r.chain}/{r.resid}/{r.name}" for r in ref_complex]
    want = set(fp["residues"])
    fp_idx = [i for i, lab in enumerate(labels) if lab in want]
    if len(fp_idx) != len(want):
        raise DesignError("footprint residues are not all present in the reference")

    meth = spec["method"]
    probe, npts = float(meth["probe_radius_A"]), int(meth["sasa_points_per_atom"])
    clash_d = float(meth["clash_distance_A"])
    free = S.residue_sasa(ref_complex, probe=probe, n_points=npts)
    crit = spec["pass_criteria"]

    # If the campaign names spill residues, split the off-footprint area into
    # the part on those residues and the part everywhere else. H1 is tested on
    # the first and H4 on the second, and H4 is the reason both are needed: a
    # model told to keep eight residues exposed can satisfy that by burying
    # eight others, and only the second column would show it.
    watch = None
    spill_idx: list[int] = []
    if spec["design"].get("spill_residues"):
        by_label = {lab: i for i, lab in enumerate(labels)}
        missing = [lab for lab in spec["design"]["spill_residues"]
                   if lab not in by_label]
        if missing:
            raise DesignError(
                f"spill residues are not in the scoring target: {missing}")
        spill_idx = [by_label[lab] for lab in spec["design"]["spill_residues"]]
        held = set(fp_idx) | set(spill_idx)
        watch = {
            "spill_on_registered_residues_A2": spill_idx,
            "spill_off_registered_residues_A2":
                [i for i in range(len(ref_complex)) if i not in held],
        }

    arm_prefixes = arm_markers(spec)

    # RFdiffusion3 writes gzipped mmCIF, one model per file, so globbing for
    # *.pdb alone finds nothing at all - and would do so only after the design
    # run had been paid for.
    paths = sorted({p for pattern in S.STRUCTURE_SUFFIXES
                    for p in Path(design_dir).glob(pattern)})
    if not paths:
        raise DesignError(
            f"no structures in {design_dir}. Looked for "
            f"{', '.join(S.STRUCTURE_SUFFIXES)}.")

    rows, errors = [], []
    for p in paths:
        try:
            mapped = map_design(S.read_structure(p), ref_complex,
                                max_rmsd_A=float(meth["max_frame_rmsd_A"]))
        except (DesignError, S.StructureError) as exc:
            errors.append({"design": p.name, "error": str(exc)})
            continue
        binder = mapped["binder"]
        sc = F.score_pose(ref_complex, fp_idx, binder, probe=probe,
                          n_points=npts, clash_distance=clash_d, free=free,
                          watch=watch)
        # Clashes against the FULL structure, including the domains the
        # designer never saw. Only the clash count is wanted here, so this is
        # a direct distance count: going through score_pose recomputed 1JK8's
        # whole free surface area once per design and discarded it, which was
        # two thirds of the time a design took to score.
        full_clash = F.count_clashes(ref_all, binder, clash_distance=clash_d)
        row = {
            "design": p.name,
            "binder_residues": mapped["binder_residues"],
            "frame_rmsd_A": mapped["rmsd_A"],
            "coverage_A2": sc["coverage_A2"],
            "specificity": sc["specificity"],
            "total_buried_A2": sc["total_buried_A2"],
            # Area buried somewhere other than the footprint. Derived, not
            # measured separately, but worth a column of its own: it is the
            # quantity the pilot actually failed on, and reading it off two
            # other columns by hand is how a comparison gets mistyped.
            "off_footprint_A2": round(
                sc["total_buried_A2"] - sc["coverage_A2"], 1),
            "clashes_groove": sc["hard_clashes"],
            "clashes_full_structure": full_clash,
        }
        if watch:
            for key in watch:
                row[key] = sc[key]
        if arm_prefixes:
            arm = arm_of(p.name, arm_prefixes)
            if arm is None:
                errors.append({
                    "design": p.name,
                    "error": "belongs to no registered arm; its name carries "
                             "none of, or more than one of, "
                             f"{sorted(arm_prefixes)}"})
                continue
            row["arm"] = arm
        row["passes"] = bool(
            row["coverage_A2"] >= crit["min_coverage_A2"]
            and row["specificity"] >= crit["min_specificity"]
            and full_clash <= crit["max_hard_clashes"])
        rows.append(row)

    rows.sort(key=lambda r: (-r["coverage_A2"], -r["specificity"]))
    cov = np.array([r["coverage_A2"] for r in rows], dtype=float)
    size = np.array([r["binder_residues"] for r in rows], dtype=float)
    r_cov_size = (round(float(np.corrcoef(cov, size)[0, 1]), 4)
                  if len(rows) > 2 and cov.std() > 0 and size.std() > 0 else None)
    # r(specificity, total buried area) is the second confounder this campaign
    # registers for the geometry arm, and it had no code behind it until the
    # first real run: the report carried one of the two. It is not expected to
    # be near zero - the objective is built so that specificity falls when area
    # is buried off the patch, which is the whole point of the pair - but it is
    # registered with a limit, and a limit nothing computes is not a limit.
    # Not `spec`: that name holds the campaign definition in this function.
    specificity = np.array([r["specificity"] for r in rows], dtype=float)
    buried = np.array([r["total_buried_A2"] for r in rows], dtype=float)
    r_spec_buried = (round(float(np.corrcoef(specificity, buried)[0, 1]), 4)
                     if len(rows) > 2 and specificity.std() > 0
                     and buried.std() > 0 else None)

    report = {
        "campaign_id": campaign_id,
        "designs_scored": len(rows),
        "designs_rejected": len(errors),
        "rejections": errors,
        "passing": sum(1 for r in rows if r["passes"]),
        "thresholds": {k: crit[k] for k in
                       ("min_coverage_A2", "min_specificity", "max_hard_clashes")},
        "expected_passing": crit.get("expected_passing_note"),
        "confounder": {
            "r_coverage_vs_binder_residues": r_cov_size,
            "r_specificity_vs_total_buried_A2": r_spec_buried,
            "limit": crit.get("max_abs_confounder_correlation"),
            "pass": (None if r_cov_size is None
                     else abs(r_cov_size) < crit["max_abs_confounder_correlation"]),
            "r_specificity_vs_total_buried_A2_pass": (
                None if r_spec_buried is None
                else abs(r_spec_buried) < crit["max_abs_confounder_correlation"]),
        },
        "best": rows[0] if rows else None,
        "designs": rows,
    }

    # Registered hypotheses, if this campaign has any. The comparison values
    # live in campaign.yaml and are therefore inside the hash: they cannot be
    # chosen after the result is known, which is the only thing that makes a
    # comparison against an earlier campaign's published numbers worth making.
    hypotheses = spec.get("hypotheses") or {}
    h1 = hypotheses.get("H1_shorter_binders_spill_less")
    if h1 and len(rows) > 2:
        from . import fold as FO  # local: only campaigns with an H1 need it
        here = [r["off_footprint_A2"] for r in rows]
        there, provenance = _comparison_values(h1, "off_footprint_A2")
        result = FO.mann_whitney_u(here, there, alternative="less")
        result.update({
            "prediction": h1["prediction"],
            "this_campaign_median_A2": round(float(np.median(here)), 1),
            "comparison_median_A2": round(float(np.median(there)), 1),
            "comparison_group": h1.get("comparison_group"),
            "comparison_provenance": provenance,
            "alpha": 0.05,
            "supported": bool(result["p"] < 0.05),
            "caveat": h1.get("caveat"),
        })
        report["H1_shorter_binders_spill_less"] = result

    # H2 is the other half of the same experiment: shorter binders spill less
    # (H1) AND cover less (H2). Registering only the benefit would be the
    # dishonest half, so the cost is registered with its comparison numbers
    # too, and both are read together - see the campaign file.
    h2 = hypotheses.get("H2_shorter_binders_cover_less")
    if h2 and rows:
        from . import fold as FO
        floor = float(crit["min_coverage_A2"])
        there, provenance = _comparison_values(h2, "coverage_A2")
        here_clearing = sum(1 for r in rows if r["coverage_A2"] >= floor)
        there_clearing = sum(1 for v in there if v >= floor)
        declared = h2.get("comparison_clearing")
        if declared is not None and int(declared) != there_clearing:
            raise DesignError(
                f"H2 declares {declared} of the comparison campaign's designs "
                f"clearing the coverage floor, but its pinned file has "
                f"{there_clearing}. One of the two is wrong and the hypothesis "
                "cannot be tested until it is known which.")
        result = FO.fisher_exact_less(
            here_clearing, len(rows) - here_clearing,
            there_clearing, len(there) - there_clearing)
        result.update({
            "prediction": h2["prediction"],
            "coverage_floor_A2": floor,
            "clearing_here": here_clearing,
            "n_here": len(rows),
            "clearing_there": there_clearing,
            "n_there": len(there),
            "comparison_group": h2.get("comparison_group"),
            "comparison_provenance": provenance,
            "alpha": 0.05,
            "supported": bool(result["p"] < 0.05),
            "why_this_is_registered": h2.get("why_this_is_registered"),
        })
        report["H2_shorter_binders_cover_less"] = result

    if arm_prefixes:
        report.update(_arm_report(spec, crit, rows, hypotheses))

    if publish:
        published.mkdir(parents=True, exist_ok=True)
        (published / "designs.json").write_text(json.dumps(report, indent=2))
        if rows:
            with (published / "designs.csv").open("w", newline="") as fh:
                w = csv.DictWriter(fh, fieldnames=FO_csv_fieldnames(rows))
                w.writeheader()
                w.writerows(rows)
    return report
