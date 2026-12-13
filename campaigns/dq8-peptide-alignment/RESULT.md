# Learning the binding register does not help. The held-out alleles say so too.

**Status: FAILED, and it failed in the specific way the registration said would
falsify it.** `campaign.yaml` was registered before the run and hashed into the
campaign id; `published/manifest.json` is the full record.

Third campaign of the peptide track. The first two failed and left a diagnosis:
every model so far assumed where the 9-residue binding core sits, and every
model so far could express only one motif. This campaign relaxed both and the
result is that neither assumption was the problem.

## What was varied, and what was not

The scoring rule was held fixed at the best (component, register) score. Only
the fitting step changed. Weight over registers is a softmax of the current
scores at a sharpness `s`, which makes the previous model a limit of this one
rather than a different thing:

| `s` | what the fitting step does |
|---|---|
| 0 | every register of a peptide shares its weight — the floor's estimator, and a fixed point |
| 0.5, 1.0 | partial commitment to the better registers |
| 4.0 | each peptide commits to its single best register: hard EM, i.e. alignment learning |

Alongside it: `k` components (1, 2, 3) for the multi-motif question, shrinkage
toward the background (0.02, 0.1, 0.3), and how much of the fitted matrix
survives against the pan-allele prior (0.75, 1.0). 72 configurations, all
chosen by leave-one-allele-out on the **training** alleles. DQ8 took no part in
the choice.

## The result

Selected configuration: **one component, sharpness 0, smoothing 0.1, prior
weight 0.75.** The procedure chose the limiting case. Component separation was
0.000 on all five folds, so the mixture never used its extra components.

| | campaign 1 | campaign 2 | campaign 3 | floor |
|---|---|---|---|---|
| mean Spearman | 0.250 | 0.423 | **0.418** | 0.438 |
| mean AUC | 0.618 | 0.669 | **0.669** | 0.675 |
| AUC, peptides never seen at any allele | 0.685 | 0.712 | 0.694 | — |
| r(score, peptide length) | +0.043 | +0.019 | +0.008 | within ±0.5 |
| r(score, hydrophobicity) | +0.485 | +0.323 | +0.344 | within ±0.5 |
| insulin B9-23 beats, of 1,000 scrambles | 922 | 948 | **945** | top quartile |

Per fold: Spearman 0.486 / 0.404 / 0.441 / 0.386 / 0.373, AUC 0.626 / 0.685 /
0.662 / 0.695 / 0.677.

## The number that settles it

This is held-out-**allele** evidence, which is worth much more than anything
measured on DQ8's own folds, because the selection never saw DQ8:

| sharpness | best AUC over the rest of the grid | mean AUC over the rest of the grid |
|---|---|---|
| 0.0 | 0.7837 | 0.7818 |
| 0.5 | 0.7761 | 0.7655 |
| 1.0 | 0.7427 | 0.7035 |
| 4.0 | 0.7152 | 0.7010 |

Monotone, and not marginally. Committing peptides to their best register costs
about 0.07 AUC on the average class II allele. Components behave the same way:
best 0.7837 at every `k`, because at sharpness 0 the components are identical by
construction, and at any sharpness that separates them the whole configuration
is already worse.

So the two assumptions this campaign was built to remove were load-bearing in
the right direction. They were not errors. Averaging over registers is a
variance-reduction device, and on this much data variance is what binds.

## The code is not broken, and there is a test for that

A negative result from a flexible model is worth nothing unless the flexibility
demonstrably works somewhere. `tests/test_align.py` plants a known 9-mer motif
at random registers inside random flanks and checks that:

- hard assignment recovers at least 7 of the 9 planted positions from 3,000
  peptides;
- it recovers more of them than sharpness 0 does, which is the mechanism this
  campaign was testing;
- two planted motifs separate into two components.

All three hold. The method works when the sample is large. It does not work
here.

## What this says the constraint actually is

Not the model class, and not compute. The clean measured DQ8 data is **2,216
training and 554 test peptides** across the five similarity-reduced folds. The
NetMHCIIpan training files hold 2,741 DQ8 peptides, but they are drawn from the
same IEDB records as the benchmark, so using them would leak the test set; there
is no second independent pile of DQ8 affinities to reach for.

The same code reaches AUC 0.784 on the average held-out class II allele and
0.669 on DQ8, which is the gap all three campaigns have now reproduced. Published
pan-allele methods report around 0.8 on DQ alleles. They get there by training
one model jointly on every allele with the groove pseudosequence as an input, so
that the 102,250 peptides of the other alleles contribute parameters, not just a
prior. Combining per-allele matrices after the fact — which is what all three
campaigns did — is a much weaker form of sharing, and three different versions of
it have now landed in the same place.

## Do not

- Add a fourth per-allele estimator, however flexible. The held-out alleles have
  now voted against extra flexibility twice: once on sharpness, once on
  components.
- Relax the floor. Three campaigns have been measured against it unchanged and
  that is the only reason the comparison means anything.
- Use the NetMHCIIpan BA records for DQ8 as extra training data without building
  a fresh similarity-reduced split. They overlap the benchmark.

## Next

One model over all alleles, with the pseudosequence as an input and the register
as a latent variable chosen by the model's own score — the architecture the
published methods actually use, reimplemented rather than run. The licence
constraint is unchanged and is about the binary: nothing here may be compared
against numbers produced by running NetMHCIIpan, and nothing here has been.

That build is where distributed compute first earns its place in this project.
The restarts in this campaign were already independent; a jointly trained
pan-allele model with a latent register has a non-convex objective, many
initialisations, and a hyperparameter surface that has to be searched on
held-out alleles rather than guessed.

## Caveat that applies to the whole track

A ranking metric on measured affinity is not a demonstration that a peptide
blocks presentation in a cell. It is the computable proxy, chosen because it has
measured labels at a scale the small-molecule task never had. The assay is still
the arbiter.

## Disclosure

Exploratory runs of this model class against the DQ8 folds preceded registration,
so the grid was not chosen blind. This is recorded in `campaign.yaml` as well.
The grid is wide and symmetric around the limiting case, the selection ran on
training alleles only, and the outcome is negative, so the risk the disclosure
guards against did not materialise. A positive result here would have needed a
fresh split to mean anything.
