"""Command line for one screening campaign, run by hand.

This is build-order step 1 from the architecture: a campaign you can run on
your own machines, with no server and no volunteer client, that produces a
published result. The work-unit split is already here, so the same campaign
can later be handed to a distributed queue without changing the science.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

from .campaign import Campaign, CampaignError
from . import (design, dock, fold, footprint, pannet, peptide, publish,
               receptor, validate, verify)

DEFAULT_CAMPAIGN = "campaigns/dq8-p1-pilot"


def _campaign(args) -> Campaign:
    return Campaign.load(args.campaign)


def cmd_register(args) -> int:
    c = _campaign(args)
    rec = c.register(force=args.force)
    print(f"campaign id:  {rec['campaign_id']}")
    print(f"definition:   sha256 {rec['definition_sha256']}")
    print(f"written to:   {c.registration_path}")
    print(f"ligands:      {len(c.ligands())} in {len(c.work_units())} work units")
    print("\nThis is the pre-registration. Changing campaign.yaml now makes a "
          "different campaign, not a revision of this one.")
    return 0


def cmd_prepare(args) -> int:
    c = _campaign(args)
    c.require_registered()
    rec = receptor.prepare(c, vina_binary=args.vina)
    print(f"structure:    {rec['pdb_id']}  sha256 {rec['structure_sha256'][:16]}...")
    print(f"receptor:     {rec['receptor_atom_count']} atoms")
    print(f"box centre:   {rec['box_center']}  size {rec['box_size']}")
    if rec["deleted_residue_distances_A"]:
        far = min(rec["deleted_residue_distances_A"].values())
        print(f"deleted {len(rec['deleted_residue_distances_A'])} incomplete residues, "
              f"nearest {far} A from the pocket")
    if "payload_sha256" in rec:
        print(f"payload:      sha256 {rec['payload_sha256'][:16]}...  "
              "(put this in campaign.yaml method.payload_sha256)")
    return 0


def cmd_units(args) -> int:
    c = _campaign(args)
    for i, unit in enumerate(c.work_units()):
        print(f"unit {i:3d}  {len(unit):2d} ligands  "
              f"{', '.join(ident for ident, _ in unit)}")
    return 0


def cmd_lock_controls(args) -> int:
    c = _campaign(args)
    rec = verify.lock_controls(c, vina_binary=args.vina, force=args.force)
    print("reference scores (kcal/mol):")
    for name, score in sorted(rec["reference_scores"].items()):
        print(f"  {name:16s} {score:8.3f}")
    print(f"tolerance: +/- {rec['tolerance_kcal_per_mol']} kcal/mol")
    return 0


def cmd_check(args) -> int:
    c = _campaign(args)
    rep = verify.check_client(c, vina_binary=args.vina)
    print(f"client: {rep['client_id']}")
    for name in sorted(rep["observed_scores"]):
        print(f"  {name:16s} reference {rep['reference_scores'][name]:8.3f}  "
              f"observed {rep['observed_scores'][name]:8.3f}  "
              f"delta {rep['deviations'][name]:+.3f}")
    print("PASS" if rep["passed"] else f"FAIL: {rep['failures']}")
    return 0 if rep["passed"] else 1


def cmd_run(args) -> int:
    c = _campaign(args)
    units = range(len(c.work_units())) if args.unit is None else [args.unit]
    for i in units:
        rec = dock.run_unit(c, i, vina_binary=args.vina)
        ok = [r for r in rec["results"] if r["status"] == "ok"]
        best = min((r["best_affinity_kcal_per_mol"] for r in ok), default=None)
        secs = sum(r.get("seconds", 0) or 0 for r in rec["results"])
        print(f"unit {i:3d}  {len(ok)}/{len(rec['results'])} docked  "
              f"best {best if best is None else f'{best:.2f}'} kcal/mol  {secs:.0f}s")
    return 0


def cmd_replicates(args) -> int:
    c = _campaign(args)
    rep = verify.replicate_agreement(c)
    print(f"units: {rep['units_total']}, replicated: {rep['units_replicated']} "
          f"({rep['replicate_fraction']:.0%}, target {rep['target_fraction']:.0%})")
    if rep["disagreements"]:
        for d in rep["disagreements"]:
            print(f"  DISAGREE unit {d['unit']} {d['ligand_id']}: "
                  f"{d['scores']} ({d['difference']:+.3f})")
    print("PASS" if rep["passed"] else "FAIL")
    return 0 if rep["passed"] else 1


def cmd_publish(args) -> int:
    c = _campaign(args)
    man = publish.publish(c)
    counts = man["counts"]
    print(f"campaign:     {man['campaign_id']}")
    print(f"results:      {counts['raw_results']} rows, {counts['ligands']} ligands, "
          f"{counts['docked_ok']} docked, {counts['failed']} failed")
    print(f"shortlist:    {counts['shortlisted']} at cutoff "
          f"{man['shortlist_rule']['cutoff']} kcal/mol")
    print(f"written to:   {c.published_dir}")
    return 0


def cmd_peptide(args) -> int:
    man = peptide.run(args.campaign)
    print(f"campaign:    {man['campaign_id']}")
    print(f"trained on:  {man['training_alleles']} class II alleles, "
          f"{man['training_peptides']} peptides, none of them {man['target_allele']}")
    print(f"transfer:    temperature {man['transfer_temperature']}, chosen on "
          f"training alleles only")
    print(f"nearest:     {', '.join(man['nearest_training_alleles'][:3])}\n")
    for f in man["per_fold"]:
        print(f"  fold {f['fold']}: n {f['n']:4d}  binders {f['binders']:3d}  "
              f"Spearman {f['spearman']:.3f}  AUC {f['auc']:.3f}")
    floor = man["floor"]
    print(f"\n  mean Spearman {man['mean_spearman']:.3f}  (floor {floor['spearman']})")
    print(f"  mean AUC      {man['mean_auc']:.3f}  (floor {floor['auc']})")
    never = man["peptides_never_seen_in_training"]
    print(f"  AUC on the {never['n']} peptides never seen in training: "
          f"{never['auc']:.3f}  ({never['binders']} binders)")
    c = man["confounders"]
    print(f"\n  score vs peptide length   r = {c['score_vs_peptide_length_r']:+.3f}")
    print(f"  score vs hydrophobicity   r = {c['score_vs_hydrophobicity_r']:+.3f}")
    pc = man["positive_control"]
    print(f"\n  {pc['name']} ({pc['sequence']}) beats "
          f"{pc['scrambles'] - pc['scrambles_scoring_better']}/{pc['scrambles']} "
          f"scrambles of itself, rank fraction {pc['rank_fraction']:.3f} "
          f"(limit {pc['limit']})")
    print("\n  pre-declared criteria:")
    for name, ok in sorted(man["checks"].items()):
        print(f"    {'pass' if ok else 'FAIL'}  {name}")
    print(f"\n  verdict: {'PASS' if man['passed'] else 'FAIL'}")
    return 0


def cmd_validate(args) -> int:
    man = validate.run(args.campaign, vina_binary=args.vina)
    corr = man["register_corroboration"]
    print(f"validation:  {man['validation_id']}")
    print(f"register:    midpoint of {corr['residues']} is nearest "
          f"{corr['nearest_pocket']} "
          f"({corr['distance_to_each_pocket_A'][corr['nearest_pocket']]} A) -- as expected\n")
    for pocket, v in man["verdicts"].items():
        if "reason" in v:
            print(f"{pocket}: {v['reason']}")
            continue
        print(f"{pocket}:  {v['active']} {v['active_score']:+.2f} kcal/mol, "
              f"rank {v['active_rank_overall']}/{v['n_scored']}")
        for name, delta in sorted(v["labelled_inactives"].items()):
            verdict = "beaten" if delta > 0 else "BEATS THE ACTIVE"
            print(f"     vs {name:28s} {delta:+.2f}  {verdict}")
        print(f"     decoys above the active: {v['decoys_scoring_better_than_active']}"
              f"/{v['decoys_total']} (limit {v['decoy_fraction_limit']:.0%})")
        print(f"     -> {'PASS' if v['passed'] else 'FAIL'}\n")
    pc = man["pose_check"]
    if pc:
        print(f"pose check ({pc['ligand']} in {pc['pocket']}, {pc['source']}):")
        for c in pc["contacts"]:
            print(f"     {c['residue']} {c['residue_name']} {c['atoms']}: "
                  f"{c['observed_distance_A']} A "
                  f"(limit {c['max_distance_A']}) "
                  f"{'ok' if c['satisfied'] else 'NOT MADE'}")
    print(f"\nrecommendation: {man['recommendation']}")
    return 0



def cmd_pannet(args) -> int:
    man = pannet.run(args.campaign)
    print(f"campaign:    {man['campaign_id']}")
    print(f"trained on:  {man['fit_alleles']} alleles, {man['training_peptides']} "
          f"peptides; early-stopped on {man['early_stopping_alleles']} more")
    print(f"network:     {man['hidden_units']} hidden units, "
          f"ensemble of {man['ensemble_size']}\n")
    floor = man["floor"]
    for label, key in (("no DQ8 data at all", "arm_transfer_only"),
                       ("plus DQ8's own folds", "arm_with_target_folds")):
        arm = man[key]
        if arm is None:
            continue
        print(f"  {label}:")
        for f in arm["per_fold"]:
            print(f"    fold {f['fold']}: n {f['n']:4d}  binders {f['binders']:3d}  "
                  f"Spearman {f['spearman']:.3f}  AUC {f['auc']:.3f}")
        print(f"    mean Spearman {arm['mean_spearman']:.3f}  "
              f"mean AUC {arm['mean_auc']:.3f}  "
              f"(floor {floor['spearman']} / {floor['auc']})")
        never = arm["peptides_never_seen_in_training"]
        print(f"    AUC on the {never['n']} peptides never seen in training: "
              f"{never['auc']:.3f}")
        c = arm["confounders"]
        print(f"    score vs length r = {c['score_vs_peptide_length_r']:+.3f}, "
              f"vs hydrophobicity r = {c['score_vs_hydrophobicity_r']:+.3f}\n")
    ctrl = man["positive_control"]
    print(f"  {ctrl['name']} beats "
          f"{ctrl['scrambles'] - ctrl['scrambles_scoring_better']} of "
          f"{ctrl['scrambles']} scrambles of itself")
    print("\n  checks:")
    for name, ok in sorted(man["checks"].items()):
        print(f"    {'PASS' if ok else 'FAIL'}  {name}")
    print(f"\n  {'PASSED' if man['passed'] else 'FAILED'}")
    return 0


def cmd_status(args) -> int:
    c = _campaign(args)
    print(f"campaign:   {c.name}")
    print(f"id:         {c.campaign_id}")
    print(f"registered: {c.registration_path.exists()}")
    print(f"prepared:   {(c.work_dir / 'receptor.pdbqt').exists()}")
    results = list((c.work_dir / "results").glob("*.json")) if (c.work_dir / "results").exists() else []
    print(f"units run:  {len(results)} result files of {len(c.work_units())} units")
    print(f"published:  {(c.published_dir / 'manifest.json').exists()}")
    return 0


def _print_checks(report: dict) -> None:
    print(f"campaign:    {report['campaign_id']}")
    print(f"verdict:     {report['verdict']}\n")
    for name, ch in report["checks"].items():
        mark = "pass" if ch["pass"] else "FAIL"
        print(f"  [{mark}] {name:28s} {ch['value']:>10}  limit {ch['limit']:>8}")
        print(f"         {ch['what']}")


def cmd_footprint(args) -> int:
    """Track B campaign 1: the surface the T cell reads."""
    spec = Path(args.campaign) / "campaign.yaml"
    report = footprint.run(spec, force=args.force)
    _print_checks(report)
    cf = report["consensus_footprint"]
    print(f"\nconsensus footprint: {cf['residue_count']} residues, "
          f"{cf['free_sasa_A2']} A^2 free surface")
    print(f"  per chain: {cf['per_chain_counts']}")
    print(f"  peptide:   {', '.join(cf['peptide_residues']) or 'none'}")
    print(f"\nreproducibility (same receptor, two crystal copies): "
          f"{report['reproducibility_jaccard']}")
    print(f"overlap between distinct receptors: {report['mean_pairwise_jaccard']}  "
          f"{report['pairwise_jaccard_distinct_tcrs']}")
    print(f"null model: {report['null_model']}")
    return 0 if report["verdict"] == "PASS" else 1


def cmd_objective(args) -> int:
    """Track B campaign 2: is the objective fit to rank designs?"""
    spec = Path(args.campaign) / "campaign.yaml"
    report = footprint.run_objective(spec)
    _print_checks(report)
    print(f"\n{'interface':<13}{'receptor':<9}{'coverage':>10}{'buried':>9}"
          f"{'specificity':>13}")
    for o in report["observed"]:
        print(f"  {o['id']:<11}{o['tcr']:<9}{o['coverage_A2']:>10.1f}"
              f"{o['total_buried_A2']:>9.1f}{o['specificity']:>13.3f}")
    n = report["null"]
    print(f"\n{n['poses']} random poses of the same receptors at the same site:")
    print(f"  coverage A^2  {n['coverage_A2']}")
    print(f"  specificity   {n['specificity']}")
    print(f"  correlation with size: coverage {n['r_coverage_vs_atoms']}, "
          f"specificity {n['r_specificity_vs_atoms']}")
    print(f"\nshortlist thresholds a design must clear: "
          f"{report['shortlist_thresholds']}")
    return 0 if report["verdict"] == "PASS" else 1


def cmd_cover_score(args) -> int:
    """Score one designed protein against the published footprint."""
    out = footprint.score_design(args.target, args.design, args.footprint)
    for k, v in out.items():
        print(f"  {k:36s} {v}")
    return 0


def cmd_design_prepare(args) -> int:
    """Write the target, contig and hotspots for a remote design run."""
    m = design.prepare(Path(args.campaign) / "campaign.yaml")
    print(f"campaign:   {m['campaign_id']}")
    print(f"target:     {m['target_residue_total']} residues {m['target_residues']}")
    print(f"tokens:     {m['tokens_at_max_binder']} at the longest binder")
    print(f"contig:     {m['contig']}")
    print(f"hotspots:   {len(m['hotspots'])} residues")
    print(f"\nwritten to {Path(args.campaign) / '_work'}: target.pdb, designs.json")
    return 0


def cmd_design_score(args) -> int:
    """Score designs returned from a remote run."""
    r = design.score_designs(Path(args.campaign) / "campaign.yaml", args.designs)
    print(f"campaign:   {r['campaign_id']}")
    print(f"scored:     {r['designs_scored']}   refused: {r['designs_rejected']}")
    print(f"passing:    {r['passing']} of {r['designs_scored']}   "
          f"thresholds {r['thresholds']}")
    c = r["confounder"]
    print(f"r(coverage, binder length): {c['r_coverage_vs_binder_residues']} "
          f"(limit {c['limit']})")
    print()
    print(f"{'design':<34}{'len':>5}{'coverage':>10}{'spec':>8}{'clash':>7}")
    for d in r["designs"]:
        print(f"{d['design'][:34]:<34}{d['binder_residues']:>5}"
              f"{d['coverage_A2']:>10.1f}{d['specificity']:>8.3f}"
              f"{d['clashes_full_structure']:>7d}")
    for e in r["rejections"]:
        print(f"REFUSED {e['design']}: {e['error']}")
    return 0


def cmd_fold_inputs(args) -> int:
    """Write RF3's input JSON for every designed sequence."""
    out = Path(args.out) if args.out else (
        Path(args.campaign) / "_work" / f"fold_inputs_{args.mode}.json")
    if args.scramble:
        r = fold.write_scramble_inputs(
            Path(args.campaign) / "campaign.yaml", args.sequences, out,
            count=args.count)
        print(f"scramble control: {r['written']} sequences -> {r['path']}")
        print(f"order seed:       {r['order_seed']}")
        return 0
    r = fold.fold_inputs(Path(args.campaign) / "campaign.yaml", args.sequences,
                         out, mode=args.mode, limit=args.limit)
    print(f"campaign:   {r['campaign_id']}")
    print(f"mode:       {r['mode']}")
    print(f"written:    {r['written']} -> {r['path']}")
    print(f"order seed: {r['order_seed']} (so a budget that runs out leaves a "
          f"random subset, not a selected one)")
    for e in r["refused"]:
        print(f"REFUSED {e['design']}: {e['error']}")
    return 0


def cmd_fold_score(args) -> int:
    """Score predictions returned from a remote fold run."""
    r = fold.score_folds(Path(args.campaign) / "campaign.yaml", args.sequences,
                         args.folds, mode=args.mode)
    print(f"campaign:   {r['campaign_id']}")
    print(f"mode:       {r['mode']}")
    print(f"scored:     {r['predictions_scored']}   "
          f"missing: {r['predictions_missing']} "
          f"(early stopped: {r['early_stopped']})")
    print(f"folding:    {r['folding']} of {r['predictions_scored']} sequences, "
          f"on {r['backbones_with_a_folding_sequence']} of "
          f"{r['backbones_seen']} backbones")
    print(f"thresholds: {r['thresholds']}")
    c = r["confounder"]
    print(f"r(RMSD, binder length):  {c['r_rmsd_vs_binder_residues']} "
          f"(limit {c['limit']})")
    print(f"r(pLDDT, binder length): {c['r_plddt_vs_binder_residues']} "
          f"(limit {c['limit']})")
    print()
    print(f"{'design':<30}{'len':>5}{'scRMSD':>9}{'pLDDT':>8}{'ipTM':>7}"
          f"{'iPAE':>7}  folds")
    for d in r["predictions"]:
        plddt = "-" if d["overall_plddt"] is None else f"{d['overall_plddt']:.3f}"
        iptm = "-" if d["iptm"] is None else f"{d['iptm']:.3f}"
        ipae = "-" if d["interface_pae_A"] is None else f"{d['interface_pae_A']:.1f}"
        print(f"{d['design'][:30]:<30}{d['binder_residues']:>5}"
              f"{d['self_consistency_rmsd_A']:>9.3f}{plddt:>8}{iptm:>7}{ipae:>7}"
              f"  {'yes' if d['folds'] else 'no'}")
    for e in r["failures"]:
        print(f"NO MODEL {e['design']}: {e['error']}")
    return 0


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(prog="dq8screen", description=__doc__,
                                formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("-c", "--campaign", default=DEFAULT_CAMPAIGN,
                   help=f"campaign directory (default: {DEFAULT_CAMPAIGN})")
    p.add_argument("--vina", default=None, help="path to the Vina binary")
    sub = p.add_subparsers(dest="command", required=True)

    commands = [
        ("register", cmd_register, "freeze and hash the definition (do this first)"),
        ("prepare", cmd_prepare, "fetch the structure and build the receptor"),
        ("units", cmd_units, "list the work units"),
        ("lock-controls", cmd_lock_controls, "record reference scores for controls"),
        ("check", cmd_check, "re-dock controls and compare with the references"),
        ("run", cmd_run, "dock one unit, or all of them"),
        ("replicates", cmd_replicates, "compare units that ran on more than one client"),
        ("publish", cmd_publish, "write the public record"),
        ("validate", cmd_validate, "retrospective validation across candidate pockets"),
        ("peptide", cmd_peptide,
         "held-out-allele test of the peptide-competition model"),
        ("pannet", cmd_pannet,
         "held-out-allele test of the pan-allele network"),
        ("footprint", cmd_footprint,
         "track B: the surface diabetogenic T cell receptors share on DQ8"),
        ("objective", cmd_objective,
         "track B: calibrate the covering objective against random poses"),
        ("cover-score", cmd_cover_score,
         "track B: score one designed protein against the published footprint"),
        ("design-prepare", cmd_design_prepare,
         "track B: write the target, contig and hotspots for a GPU design run"),
        ("design-score", cmd_design_score,
         "track B: score designs returned from a GPU run"),
        ("fold-inputs", cmd_fold_inputs,
         "track B: write RF3's input JSON for the designed sequences"),
        ("fold-score", cmd_fold_score,
         "track B: score forward folds against the registered criteria"),
        ("status", cmd_status, "where this campaign has got to"),
    ]
    for name, fn, help_text in commands:
        sp = sub.add_parser(name, help=help_text)
        sp.set_defaults(func=fn)
        if name in ("register", "lock-controls", "footprint"):
            sp.add_argument("--force", action="store_true",
                            help="overwrite an existing record")
        if name == "run":
            sp.add_argument("--unit", type=int, default=None,
                            help="unit index; omit to run every unit")
        if name == "design-score":
            sp.add_argument("--designs", required=True,
                            help="directory of design PDBs from the GPU run")
        if name in ("fold-inputs", "fold-score"):
            sp.add_argument("--sequences", required=True,
                            help="ProteinMPNN output directory (needs "
                                 "--write_structures 1)")
            sp.add_argument("--mode", default="monomer",
                            choices=["monomer", "complex"],
                            help="fold the binder alone, or with the target")
        if name == "fold-inputs":
            sp.add_argument("--out", default=None, help="where to write the JSON")
            sp.add_argument("--limit", type=int, default=None,
                            help="write only the first N, in the seeded order")
            sp.add_argument("--scramble", action="store_true",
                            help="write the composition-preserving decoy control")
            sp.add_argument("--count", type=int, default=10,
                            help="how many scrambles (with --scramble)")
        if name == "fold-score":
            sp.add_argument("--folds", required=True,
                            help="RF3 output directory from the GPU run")
        if name == "cover-score":
            sp.add_argument("--target", required=True,
                            help="the complex the footprint was published in")
            sp.add_argument("--design", required=True,
                            help="the designed protein, placed on the target")
            sp.add_argument("--footprint", required=True,
                            help="consensus_footprint.json from the footprint campaign")

    args = p.parse_args(argv)
    try:
        return args.func(args)
    except (CampaignError, footprint.FootprintError,
            design.DesignError, fold.FoldError) as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 2


if __name__ == "__main__":
    raise SystemExit(main())
