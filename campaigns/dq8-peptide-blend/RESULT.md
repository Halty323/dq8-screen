# The prior adds nothing on DQ8, and the reason is that DQ8 is the hard case

Pre-registration: [`campaign.yaml`](campaign.yaml), id `dq8-peptide-blend-653375af0a0c`.
Record: [`published/manifest.json`](published/manifest.json). Follow-up to
[`dq8-peptide-competition`](../dq8-peptide-competition/RESULT.md).

**FAIL, narrowly.** Mean AUC 0.669 and Spearman 0.423, against a floor of 0.675 and 0.438.
Blending a pan-allele prior into DQ8's own data lands on the floor, not above it.

| | pan-allele only | pan-allele + DQ8's own folds | floor (DQ8's own folds alone) |
|---|---|---|---|
| mean Spearman | 0.250 | 0.423 | **0.438** |
| mean AUC | 0.618 | 0.669 | **0.675** |
| AUC, peptides never seen in training | 0.685 | 0.712 | — |
| score vs peptide length, r | +0.043 | +0.019 | — |
| score vs hydropathy, r | +0.485 | +0.323 | — |
| insulin B9-23 vs 1,000 of its own scrambles | beats 922 | **beats 948** | — |
| verdict | FAIL | FAIL | — |

The blend weight, 0.75 on DQ8's own data, was chosen by leave-one-allele-out on the
training alleles; DQ8 took no part in choosing it. The difference from the floor, 0.669
against 0.675, is well inside the floor's own fold-to-fold spread of 0.036.

## The number that explains both failures

The leave-one-allele-out sweep that picked the blend weight is itself a measurement, and it
is the most useful thing in this run:

| blend weight on the allele's own data | 0.0 | 0.25 | 0.5 | **0.75** | 0.9 | 1.0 |
|---|---|---|---|---|---|---|
| mean AUC over held-out **training** alleles | 0.729 | 0.761 | 0.778 | **0.785** | 0.783 | 0.780 |

The same model, the same code, the same procedure: **AUC 0.785 on the average class II
allele, 0.669 on DQ8.**

So this is not simply a weak model. It is a model that works acceptably across class II and
then loses about 0.12 of AUC specifically on DQ8. That is consistent with what the
literature reports for the DQ locus — [HLA-DQ2.5 is known to recognise multiple distinct
motifs, with prediction performance varying across
them](https://onlinelibrary.wiley.com/doi/full/10.1111/imm.13279) — and a single
position-specific matrix can represent exactly one motif. If DQ8 binds through more than
one register or motif, a PSSM cannot express it, no matter how it is fitted or primed.

**DQ8 is a harder prediction target than class II in general.** That is worth knowing
before building a distributed system around it, and it was not visible from the floor alone.

## What follows, specifically

The pre-registration said that failing again would mean the next thing to try is a
different model class, not a different prior. That is what happened, and the diagnosis
above names the deficiency precisely: **a model that learns the core alignment jointly
rather than assuming one motif.** That is the NNAlign idea, it is why published pan-allele
methods reach AUC around 0.8 on DQ alleles, and the training data for it is already
downloaded: 102,250 peptides over 49 alleles, plus DQ8's own 2,741.

It is also the first point in this project where volunteer compute would earn its place.
Fitting a PSSM takes seconds. Fitting an alignment-learning model over 100,000 peptides,
across folds and hyperparameters, with held-out-allele validation each time, does not.

Two things not to do next. Do not try a third prior or a third weighting scheme; the
measurement above says the ceiling is the motif assumption. Do not relax the floor because
0.669 is close to it — the floor is a floor.

## Carried over unchanged

The positive control strengthens: insulin B9-23 now beats 948 of 1,000 scrambles of itself,
up from 922. Both confounder correlations improve. Neither changes the verdict, and neither
was allowed to.

Same limits as before: around 110 peptides and 15 to 17 binders per fold, so fold-level
numbers are noisy. Not a reimplementation of NetMHCIIpan and not comparable to numbers
produced by running it — see the licensing section of
[`SURVEY.md`](../dq8-peptide-competition/SURVEY.md). Affinity ranking is the computable
proxy for blocking presentation, not a demonstration of it.

## Reproducing it

```bash
export PYTHONPATH=src
python3 -m dq8screen.cli -c campaigns/dq8-peptide-blend peptide
```

About nine minutes on one core, most of it the blend-weight sweep.
