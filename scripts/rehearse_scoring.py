#!/usr/bin/env python3
"""Run the whole scoring path at a campaign's real scale, on synthetic input.

Why: every test in this repository runs the scorers on a 20-residue toy binder
against a 60-residue toy target, which says nothing about what 100 designs and
400 predictions cost - and that cost is paid on a GPU box billing by the hour.
This builds input at the real scale, in the real formats, and times each arm.

The designs are not science and are not meant to pass anything. The binder is
a real 60-85 residue chunk of the T1D3 receptor already superposed onto 1JK8,
rotated and shifted, so each one has the atom count, the chain layout and the
on-target geometry a real design has. Predictions are the design's own binder
with gaussian noise on it, which is how a self-consistency RMSD gets a spread.

It writes nothing into the campaign it rehearses: the campaign is copied to the
work directory first, because `score_designs` and `score_folds` publish into
`published/`, and a fixture's numbers must never end up there.

    python3 scripts/rehearse_scoring.py [campaign_dir] [--work DIR]
                                        [--backbones N] [--per-backbone N]
                                        [--complexes N]
"""

from __future__ import annotations

import argparse
import gzip
import json
import shutil
import sys
import time
from pathlib import Path

import numpy as np
import yaml

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from dq8screen import design as D          # noqa: E402
from dq8screen import fold as FO           # noqa: E402
from dq8screen import footprint as F       # noqa: E402
from dq8screen import structure as S       # noqa: E402

sys.path.insert(0, str(Path(__file__).resolve().parent))
import fold_controls as FC                 # noqa: E402

FOOTPRINT_CAMPAIGN = ROOT / "campaigns" / "dq8-tcr-footprint"
CONTROL_INTERFACE = "6DFX-copy1"
COLS = ["group_PDB", "id", "type_symbol", "label_atom_id", "label_alt_id",
        "label_comp_id", "label_asym_id", "label_seq_id",
        "Cartn_x", "Cartn_y", "Cartn_z", "pdbx_PDB_model_num"]


def cif_text(chains: list[tuple[str, list]], name: str) -> str:
    """mmCIF with label_* columns only, which is what rfd3 and rf3 both emit."""
    rows, serial = [], 1
    for chain, residues in chains:
        for i, r in enumerate(residues, start=1):
            for an, el, xyz in zip(r.atom_names, r.elements, r.coords):
                quoted = f'"{an}"' if "'" in an else an
                rows.append(f"ATOM {serial} {el} {quoted} . {r.name} {chain} {i} "
                            f"{xyz[0]:.3f} {xyz[1]:.3f} {xyz[2]:.3f} 1")
                serial += 1
    header = "\n".join(f"_atom_site.{c}" for c in COLS)
    return f"data_{name}\n#\nloop_\n{header}\n" + "\n".join(rows) + "\n#\n"


def rotation(axis, degrees: float) -> np.ndarray:
    a = np.asarray(axis, float)
    a = a / np.linalg.norm(a)
    t = np.radians(degrees)
    k = np.array([[0, -a[2], a[1]], [a[2], 0, -a[0]], [-a[1], a[0], 0]])
    return np.eye(3) + np.sin(t) * k + (1 - np.cos(t)) * (k @ k)


def moved(residues, matrix=None, shift=None, centre=None, noise=None, rng=None):
    out = []
    for r in residues:
        xyz = r.coords
        if matrix is not None:
            xyz = (xyz - centre) @ matrix.T + centre
        if shift is not None:
            xyz = xyz + shift
        if noise:
            xyz = xyz + rng.normal(0, noise, xyz.shape)
        out.append(S.Residue(r.chain, r.resid, r.name, r.letter, r.atom_names,
                             r.elements, xyz))
    return out


def renumbered(residues):
    return [S.Residue(r.chain, str(i), r.name, r.letter, r.atom_names,
                      r.elements, r.coords)
            for i, r in enumerate(residues, start=1)]


def confidences(rng, *, chains: int) -> dict:
    plddt = round(float(rng.uniform(0.35, 0.95)), 3)
    iptm = round(float(rng.uniform(0.2, 0.9)), 3)
    pae = [[None if i == j else round(float(rng.uniform(3, 14)), 2)
            for j in range(chains)] for i in range(chains)]
    return {"overall_plddt": plddt, "overall_pae": 9.0, "overall_pde": 5.0,
            "ptm": 0.7, "iptm": iptm, "has_clash": False,
            "ranking_score": round(0.8 * iptm + 0.14, 3),
            "chain_ptm": [plddt] * chains, "chain_pair_pae": pae}


def write_prediction(out: Path, example_id: str, chains, rng, *,
                     early: bool = False) -> None:
    out.mkdir(parents=True, exist_ok=True)
    if early:
        # RF3 below its pLDDT threshold: a ranking file saying so, no model.
        (out / f"{example_id}_ranking_scores.csv").write_text(
            "example_id,seed,sample,ranking_score,early_stopped\n"
            f"{example_id},0,0,,True\n")
        return
    (out / f"{example_id}_ranking_scores.csv").write_text(
        "example_id,seed,sample,ranking_score,early_stopped\n"
        f"{example_id},0,0,0.5,False\n")
    (out / f"{example_id}_model.cif").write_text(cif_text(chains, example_id))
    (out / f"{example_id}_summary_confidences.json").write_text(
        json.dumps(confidences(rng, chains=len(chains))))


def build(campaign: Path, work: Path, n_backbones: int, per_backbone: int,
          n_complexes: int, seed: int = 7, n_decoy_complexes: int = 0) -> dict:
    spec = yaml.safe_load((campaign / "campaign.yaml").read_text())
    fspec = yaml.safe_load((FOOTPRINT_CAMPAIGN / "campaign.yaml").read_text())
    groove = {k: tuple(v) for k, v in fspec["reference"]["groove_domains"].items()}
    cache = FOOTPRINT_CAMPAIGN / "_work" / "structures"

    ref_by = S.by_chain(S.parse_pdb(F.fetch(spec["reference"]["pdb_id"],
                                            cache).read_text()))
    iface = next(i for i in fspec["interfaces"] if i["id"] == CONTROL_INTERFACE)
    placed = F.superpose_onto_reference(
        iface, F.fetch(iface["pdb_id"], cache),
        {"alpha1": ref_by["A"], "beta1": ref_by["B"]}, groove)
    tcr = placed["tcr_residues"]
    kept = list(D._groove_residues(ref_by, spec).values())
    kept_renum = [renumbered(rs) for rs in kept]
    target_xyz = np.concatenate([r.coords for rs in kept for r in rs])
    centre = target_xyz.mean(axis=0)

    # The receptor residue that comes closest to the groove, so the window
    # taken around it sits on the patch rather than somewhere on the far side.
    hot = int(np.argmin([
        np.sqrt(((r.coords[:, None, :] - target_xyz[None, :, :]) ** 2)
                .sum(axis=2)).min() for r in tcr]))

    lo, hi = spec["design"]["binder_length_range"]
    # A two-arm campaign's designs carry the arm in their file name, because
    # that is how rfd3 names its output: the inputs file's top-level key
    # becomes the prefix. score_designs attributes each design to an arm from
    # that prefix and REJECTS one that matches none, so a rehearsal that wrote
    # campaign 5's flat names would reject every design and still look like it
    # had run.
    arm_ids = [a["id"] for a in (spec["design"].get("arms") or [])]
    rng = np.random.default_rng(seed)
    designs = work / "designs"
    seqs = work / "sequences"
    folds = work / "folds"
    folds_scramble = work / "folds_scramble"
    folds_scramble_complex = work / "folds_scramble_complex"
    folds_complex = work / "folds_complex"
    for d in (designs, seqs, folds, folds_scramble, folds_scramble_complex,
              folds_complex):
        d.mkdir(parents=True, exist_ok=True)

    shapes: dict[str, list] = {}
    n_early = n_scramble = n_complex = n_scramble_complex = 0
    for i in range(n_backbones):
        length = int(rng.integers(lo, hi + 1))
        start = max(0, min(len(tcr) - length,
                           hot - length // 2 + int(rng.integers(-8, 9))))
        binder = renumbered(moved(
            tcr[start:start + length], rotation(rng.normal(size=3),
                                                rng.normal(0, 8.0)),
            rng.normal(0, 1.5, size=3), centre))
        # THE REAL NAME rfd3 WRITES, copied off the pod's own directory
        # listing on 17 Dec 2026: `<input file stem>_<key>_<batch>_model_<k>`,
        # and with one input file per arm the stem carries the arm as well, so
        # a baseline design is really
        # `designs.baseline_dq8-binder-exposed-baseline_12_model_3.cif.gz`.
        # This fixture used to write `designs_<key>_...`, the same shape the
        # scorer was looking for, so the rehearsal agreed with the scorer and
        # neither agreed with rfd3. A fixture that invents the names it is
        # testing cannot find a naming fault - the same way the complex
        # fixture could not find campaign 5's frame tolerance while it placed
        # every predicted target exactly on the reference.
        if arm_ids:
            arm = arm_ids[i % len(arm_ids)]
            stem = (f"designs.{arm}_{spec['name']}-{arm}_"
                    f"{i // len(arm_ids)}_model_0")
        else:
            stem = f"{i}_model_0"
        (designs / f"{stem}.cif.gz").write_bytes(gzip.compress(cif_text(
            [("A", binder)] + list(zip("BCD", kept_renum)), stem).encode()))

        for j in range(per_backbone):
            name = f"{stem}_b{j}_d0"
            (seqs / f"{name}.cif").write_text(cif_text(
                [("A", binder)] + list(zip("BCD", kept_renum)), name))
            noisy = renumbered(moved(binder, noise=float(rng.uniform(0.2, 2.0)),
                                     rng=rng))
            shapes[name] = noisy
            early = bool(rng.random() < 0.05)
            n_early += early
            write_prediction(folds / f"{name}__monomer", f"{name}__monomer",
                             [("A", noisy)], rng, early=early)
            if n_scramble < 10 and j == 0:
                # Same length, different sequence: the decoy arm compares
                # position against position, not by alignment.
                write_prediction(folds_scramble / f"{name}__scramble",
                                 f"{name}__scramble", [("A", noisy)], rng)
                n_scramble += 1
            if n_scramble_complex < n_decoy_complexes and j == 0:
                # Campaign 5's second decoy: a shuffled binder folded WITH the
                # target. It costs a complex fold each, so it is built at the
                # registered count and no more.
                chains = complex_chains(
                    noisy, kept_renum, rng,
                    target_noise=target_noise(n_scramble_complex))
                write_prediction(
                    folds_scramble_complex / f"{name}__scramble_complex",
                    f"{name}__scramble_complex", chains, rng)
                n_scramble_complex += 1
            if n_complex < n_complexes and j == 0:
                # In RF3's own frame, so the scorer has to recover ours.
                chains = complex_chains(noisy, kept_renum, rng,
                                        target_noise=target_noise(n_complex))
                write_prediction(folds_complex / f"{name}__complex",
                                 f"{name}__complex", chains, rng)
                n_complex += 1
    return {"backbones": n_backbones, "sequences": n_backbones * per_backbone,
            "early_stopped": int(n_early), "scrambles": n_scramble,
            "decoy_complexes": n_scramble_complex,
            "complexes": n_complex,
            # Kept so the complex arm can be built after the slate is known,
            # which is the order the pod script runs in: geometry, monomer,
            # slate, complexes. Building them up front would hide a slate that
            # names designs nothing ever folded.
            "_shapes": shapes, "_kept_renum": kept_renum,
            "_target_chains": [(letter, rs)
                               for letter, rs in zip("ABC", kept_renum)]}


def target_noise(index: int) -> float:
    """How far this rehearsal puts a predicted target from the reference.

    THE REHEARSAL USED TO PUT IT EXACTLY THERE, and that is why it could not
    see campaign 5's worst fault. Its synthetic complexes COPIED the target and
    the scorer recovered the frame to 0.0004 A, so a registered tolerance of
    1.0 A looked met - while on the real hardware every one of 25 predicted
    complexes came back between 1.333 and 9.228 A and had its geometry refused.
    A rehearsal that only ever feeds a perfect target cannot rehearse the
    decision about an imperfect one.

    So one complex in three is displaced well past any plausible tolerance and
    the rest sit near where a real prediction sits. Deterministic in the index
    rather than drawn, so the rehearsal exercises both branches every time
    instead of usually.
    """
    return 9.0 if index % 3 == 2 else 1.2


def complex_chains(binder, kept_renum, rng, *, target_noise: float = 0.0):
    """A predicted complex: the whole thing in RF3's own frame, with the target
    displaced by `target_noise` so the frame check has something to decide."""
    turn = rotation([0, 0, 1], float(rng.uniform(0, 360)))
    zero = np.zeros(3)
    chains = [("A", moved(binder, turn, None, zero))]
    for c, rs in zip("BCD", kept_renum):
        placed = moved(rs, turn, None, zero)
        if target_noise:
            placed = moved(placed, noise=target_noise, rng=rng)
        chains.append((c, renumbered(placed)))
    return chains


def write_slate_complexes(work: Path, built: dict, names: list[str],
                          seed: int = 11) -> int:
    """Complex predictions for exactly the designs the slate named.

    Built after the slate rather than before it, which is the order the pod
    script runs in. Building them up front would hide the fault this is here to
    catch: a slate that names designs nothing ever folded.
    """
    out = work / "folds_complex"
    out.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(seed)
    written = 0
    for name in names:
        shape = built["_shapes"].get(name)
        if shape is None:
            print(f"  the slate names {name}, which the fixture never built")
            continue
        chains = complex_chains(shape, built["_kept_renum"], rng,
                                target_noise=target_noise(written))
        write_prediction(out / f"{name}__complex", f"{name}__complex",
                         chains, rng)
        written += 1
    return written


def write_target_controls(work: Path, built: dict, seed: int = 13) -> None:
    """The target folded twice: with alignments and with them withheld.

    The second is the MSA-delivery control. The fixture gives the two different
    shapes, because two IDENTICAL predictions are what that control is looking
    for and a rehearsal that fed it identical ones would report a delivery
    failure every time.
    """
    out = work / "folds_target"
    rng = np.random.default_rng(seed)
    for example_id, noise in ((FC.EXAMPLE_MSA, 0.4), (FC.EXAMPLE_NOMSA, 6.0)):
        chains = [(letter, renumbered(moved(rs, noise=noise, rng=rng)))
                  for letter, rs in built["_target_chains"]]
        write_prediction(out / example_id, example_id, chains, rng)


def main(argv: list[str]) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("campaign", nargs="?",
                    default=str(ROOT / "campaigns" / "dq8-binder-fold"))
    ap.add_argument("--work", default="/tmp/dq8-rehearsal")
    ap.add_argument("--backbones", type=int, default=100)
    ap.add_argument("--per-backbone", type=int, default=4)
    ap.add_argument("--complexes", type=int, default=20,
                    help="ignored when the campaign registers a complex slate")
    ap.add_argument("--decoy-complexes", type=int, default=0)
    args = ap.parse_args(argv[1:])

    source = Path(args.campaign).resolve()
    work = Path(args.work).resolve()
    if work.exists():
        shutil.rmtree(work)
    work.mkdir(parents=True)

    # A copy, because the scorers publish and a fixture's numbers must not end
    # up in a campaign's published/ directory.
    campaign = work / source.name
    campaign.mkdir()
    shutil.copy(source / "campaign.yaml", campaign / "campaign.yaml")
    shutil.copytree(source / "published", campaign / "published")
    for stale in ("designs.json", "designs.csv"):
        (campaign / "published" / stale).unlink(missing_ok=True)
    for stale in campaign.glob("published/folds_*"):
        stale.unlink()
    (campaign / "_work").symlink_to(source / "_work")

    spec_doc = yaml.safe_load((campaign / "campaign.yaml").read_text())
    slate_spec = (spec_doc.get("fold") or {}).get("complex_slate")
    # A campaign with a registered slate builds its complexes AFTER the slate is
    # computed, so --complexes does not apply to it.
    up_front = 0 if slate_spec else args.complexes
    decoy_complexes = args.decoy_complexes or (5 if slate_spec else 0)

    print(f"building the fixture in {work} ...")
    built = build(campaign, work, args.backbones, args.per_backbone,
                  up_front, n_decoy_complexes=decoy_complexes)
    print("  " + ", ".join(f"{k}: {v}" for k, v in built.items()
                           if not k.startswith("_")))
    print()

    spec = campaign / "campaign.yaml"
    times: dict[str, float] = {}

    def timed(label, fn):
        start = time.time()
        got = fn()
        times[label] = time.time() - start
        return got

    designs = timed(f"score_designs ({built['backbones']} backbones)",
                    lambda: D.score_designs(spec, work / "designs"))
    timed(f"fold_inputs ({built['sequences']} sequences)",
          lambda: FO.fold_inputs(spec, work / "sequences", work / "inputs.json"))
    monomer = timed(f"score_folds monomer ({built['sequences']})",
                    lambda: FO.score_folds(spec, work / "sequences",
                                           work / "folds"))
    decoy = timed(f"score_folds scramble ({built['scrambles']})",
                  lambda: FO.score_folds(spec, work / "sequences",
                                         work / "folds_scramble",
                                         mode="scramble"))
    decoy_complex = None
    if built["decoy_complexes"]:
        decoy_complex = timed(
            f"score_folds scramble_complex ({built['decoy_complexes']})",
            lambda: FO.score_folds(spec, work / "sequences",
                                   work / "folds_scramble_complex",
                                   mode="scramble_complex"))

    slate = cut = arm = None
    complexes = None
    if slate_spec:
        slate = timed("complex_slate", lambda: FO.complex_slate(spec))
        cut = FO.cut_slate(slate, budget=len(slate["order"]))
        timed(f"fold_inputs complex, slate of {len(cut['order'])}",
              lambda: FO.fold_inputs(spec, work / "sequences",
                                     work / "inputs_complex.json",
                                     mode="complex", names=cut["order"],
                                     msa_dir=campaign / "_work" / "msas"))
        n = write_slate_complexes(work, built, cut["order"])
        built["complexes"] = n
        if n:
            complexes = timed(f"score_folds complex ({n})",
                              lambda: FO.score_folds(spec, work / "sequences",
                                                     work / "folds_complex",
                                                     mode="complex"))
        if complexes:
            arm = timed("complex_arm_report (H4, slates kept apart)",
                        lambda: FO.complex_arm_report(spec))
        write_target_controls(work, built)
        start = time.time()
        FC.target_check(campaign, work / "folds_target")
        times["target controls + MSA delivery"] = time.time() - start
    elif built["complexes"]:
        complexes = timed(f"score_folds complex ({built['complexes']})",
                          lambda: FO.score_folds(spec, work / "sequences",
                                                 work / "folds_complex",
                                                 mode="complex"))
    if not slate_spec:
        timed("survivors", lambda: FO.survivors(spec))

    print(f"{'step':40s} {'seconds':>8s}")
    for label, seconds in times.items():
        print(f"{label:40s} {seconds:8.1f}")
    print(f"{'TOTAL':40s} {sum(times.values()):8.1f}")
    print()
    print(f"geometry: {designs['designs_scored']} scored, "
          f"{designs['designs_rejected']} rejected")
    print(f"monomer:  {monomer['predictions_scored']} scored, "
          f"{monomer['predictions_missing']} missing "
          f"({monomer['early_stopped']} early stopped)")
    print(f"decoy:    {decoy['decoy']['scrambles_clearing_the_filter']} of "
          f"{decoy['decoy']['scrambles_scored']} cleared the filter")
    if decoy_complex:
        d = decoy_complex["decoy"]
        print(f"complex decoy: {d['scrambles_clearing_the_filter']} of "
              f"{d['scrambles_scored']} cleared {d['measures']} "
              f"(discriminates: {d['filter_discriminates']})")
    if slate:
        print(f"slate:    {len(slate['survivors'])} survivor(s), "
              f"{len(slate['best'])} best, {len(slate['random'])} random, "
              f"from {slate['eligible']} eligible")
        if slate["short_of_the_registered_best"] or \
                slate["short_of_the_registered_random"]:
            print(f"          short of the registered slate by "
                  f"{slate['short_of_the_registered_best']} best and "
                  f"{slate['short_of_the_registered_random']} random")
    if arm:
        for key in ("best", "random"):
            a = arm[key]
            print(f"  {a['slate']:34s} {a['scored']:3d} scored, "
                  f"{a['clearing_the_interface_criterion']} confident "
                  f"({a['interface_criterion']}), "
                  f"{a['passing_every_criterion']} passing")
        h4 = arm.get("H4_most_complexes_are_not_confident")
        if h4:
            print(f"  H4: {h4['clearing_both']} of {h4['scored']} of the "
                  f"random slate confident (supported: {h4['supported']})")
    if complexes:
        row = complexes["predictions"][0]
        print(f"complex:  {complexes['predictions_scored']} scored, frame "
              f"recovered to {row['predicted_frame_rmsd_A']} A")
    print()
    print("None of these numbers mean anything about protein design. The "
          "timings do.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main(sys.argv))
