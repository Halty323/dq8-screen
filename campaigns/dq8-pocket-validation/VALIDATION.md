# Retrospective validation: which DQ8 pocket, and does the scoring discriminate?

Run after the pilot screen failed to rank the one compound with measured DQ8 binding.
Pre-registered in `validation.yaml`, frozen and hashed before anything ran.

**Verdict: do not run a large docking screen against this target with AutoDock Vina
affinity as the ranking metric. The pocket is now right and the pose is right; the
scoring is not.**

---

## What was tested

19 compounds docked into each of the four anchor pockets of HLA-DQ8 (1JK8), 76 runs.

Labels come from measured results in the literature, never from docking:

| Compound | Label | Evidence |
|---|---|---|
| methyldopa | **active** | Binds DQ8, K_D 26.2 ± 4.2 µM by ITC; blocks presentation, IC50 3–50 µM |
| α-methylnorepinephrine | **inactive** | Methyldopa's own metabolite; tested, did not inhibit in vitro or in vivo |
| methyldopa-des-carboxy | **inactive** | Removing the carboxylic acid abrogates activity (SAR) |
| α-methyl-phenylalanine | **inactive** | Removing the benzene hydroxyls abrogates activity (SAR) |
| 12 decoys | decoy | No reported DQ8 activity |
| 3 relatives | unknown | Excluded from every metric |

All from [Ostrov et al., JCI 2018](https://www.jci.org/articles/view/97739/pdf).

## Finding 1: the pilot screened the wrong pocket

The pilot's box was centred on the peptide's N-terminal residues, near **P1**. The
published methyldopa site is **P6**, 16.9 Å away.

This is not a judgement call. The core 9-mer of insulin B:11-23 occupies peptide
residues 3–11, so the anchor pockets are the side-chain sites of residues 3 (P1),
6 (P4), 8 (P6) and 11 (P9). Ostrov et al. model methyldopa hydrogen-bonding to
DQα Asn62 and DQβ Tyr30; the midpoint of those two side chains lands **1.43 Å from
P6** and 17.4 Å from P1. The campaign definition checks this at run time and refuses
to dock if the register is wrong.

So the pilot's negative result was over-determined: methyldopa was never predicted to
bind the pocket it was docked into.

## Finding 2: the pose is right

In P6, the best methyldopa pose makes both hydrogen bonds the published model predicts:

| Contact | Observed | Limit |
|---|---|---|
| DQα Asn62 (OD1/ND2) | 2.78 Å | 3.5 Å |
| DQβ Tyr30 (OH) | 2.86 Å | 3.5 Å |

This is a real positive and it matters: the receptor preparation, the register, the
pocket and the docking geometry all work. An independent prediction from the literature
was reproduced without being fitted to.

## Finding 3: the scoring still cannot discriminate

Every pocket failed the pre-declared criteria.

| Pocket | methyldopa | Rank | Beats all 3 measured inactives | Decoys above it |
|---|---|---|---|---|
| P1 | −5.70 | 7/19 | no | 4/12 |
| P4 | −5.88 | 7/19 | yes | 4/12 |
| **P6** | −5.81 | 7/19 | **yes** | 4/12 |
| P9 | −5.76 | 9/19 | no | 5/12 |

The same four compounds beat methyldopa in every pocket: quercetin, naproxen,
ibuprofen and tryptophan. They are simply the largest and most aromatic things in the
set. Nothing about the pocket changes that.

There is one encouraging signal. In P4 and P6, methyldopa outscores all three of its
measured-inactive close analogues; in P1 and P9 it does not. Within a congeneric series,
the published pocket does order compounds the way the measurements do.

**But that signal is not strong enough to act on.** The margins are 0.19–0.59 kcal/mol,
well inside AutoDock Vina's own error, and they rest on one active. Treating them as
evidence of a working method would be exactly the self-deception the pre-registration
exists to prevent.

## Finding 4: ligand efficiency is worse, not better

The pilot write-up suggested ligand efficiency "reorders the list usefully". That was
wrong, and this run corrects it. Ranked by score per heavy atom, methyldopa falls to
15th of 19 in P6 and 16th in P1, with 9–10 decoys above it. Normalising by size simply
swaps a bias toward large compounds for a bias toward tiny ones: metformin and salicylic
acid rise to the top. Neither metric is usable here.

## What this means for the project

**Compute is not the bottleneck, and more of it would not have helped.** Scaling this
setup to a billion compounds would have produced a confident ranking of molecular weight.

Three things follow, in order:

1. **Change the scoring, not the library.** The architecture already plans a rescoring
   stage with a learned affinity model. That stage is not an optimisation; it is load-
   bearing, and it should be built and validated before any screen runs.
2. **The actives problem is the real blocker, and it is not solvable with compute.**
   There is essentially one well-characterised small-molecule DQ8 binder in the public
   literature. A statistically meaningful benchmark needs tens of actives. The Ostrov
   group tested 142 docked compounds and found 109 that blocked T cell responses, plus
   10 of 39 FDA-approved drugs; those compound identities are in supplementary tables,
   not in the text. **Getting that list is the highest-value next step, and it is a
   conversation, not a computation.**
3. **This result is worth showing a lab.** A reproducible pipeline, a pre-registered
   negative, and a correctly reproduced published binding pose is a more credible
   opening than a shortlist of compounds nobody has checked.

## Honest limits of this validation

One active and three inactives cannot establish enrichment. This is a falsification
test, not a benchmark: a pocket that fails here is not worth screening, but passing
would not have proved the method works. The decoys are presumed inactive because nothing
is published about them, which is weaker than a measurement. And docking a single rigid
receptor conformation ignores the flexibility of an MHC class II groove.

## Reproducing it

```bash
export PYTHONPATH=src VINA_BINARY=./bin/vina
python3 -m dq8screen.cli -c campaigns/dq8-pocket-validation validate
```

About 20 minutes on one core. Outputs land in `published/`:
`validation.registered.json`, `validation.results.csv`, `validation.manifest.json`.
