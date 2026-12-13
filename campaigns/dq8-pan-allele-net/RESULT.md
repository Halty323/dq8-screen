# The pan-allele network is the best class II model here and the worst DQ8 one

**Status: FAILED.** `campaign.yaml` was registered before the run and hashed
into the campaign id; `published/manifest.json` is the full record. Three of
seven pre-registered checks failed, and two of the three are failures no
previous campaign had.

Fourth and last campaign of the peptide track. It tests the only architecture
the first three did not: one set of parameters trained on every allele at once,
with the groove's 34 residues as an input, so that a peptide measured against
DRB1\*0101 moves the parameters that score a DQ8 peptide. The register is latent
— every 9-mer window is scored, the peptide's prediction is the best of them,
and only that window is trained on.

## The result

| | no DQ8 data at all | plus DQ8's own folds | floor |
|---|---|---|---|
| mean Spearman | 0.299 | **0.306** | 0.438 |
| mean AUC | 0.643 | **0.640** | 0.675 |
| AUC, peptides never seen at any allele | 0.706 | 0.780 | — |
| r(score, peptide length) | −0.016 | −0.021 | within ±0.5 |
| r(score, hydrophobicity) | +0.565 | **+0.564** | within ±0.5 ❌ |
| insulin B9-23 beats, of 1,000 scrambles | — | **341** | top quartile ❌ |

| check | result |
|---|---|
| beats the floor on Spearman | ❌ 0.306 vs 0.438 |
| beats the floor on AUC | ❌ 0.640 vs 0.675 |
| beats the floor on peptides never seen at any allele | ✅ 0.780 |
| transfer arm beats the first campaign's pure transfer | ✅ 0.299 / 0.643 vs 0.250 / 0.618 |
| peptide-length confounder within ±0.5 | ✅ −0.021 |
| hydrophobicity confounder within ±0.5 | ❌ +0.564 |
| insulin B9-23 in the top quartile of its scrambles | ❌ rank fraction 0.659 |

## What it did well, which is the part that makes the failure interesting

On held-out **training** alleles — the seven never used for fitting — the
ensemble reaches **AUC 0.75 to 0.79**, matching the best the matrix campaigns
ever managed and reaching it with a genuinely shared parameterisation rather
than a post-hoc combination. Parameter sharing also beat prior-only transfer on
DQ8 itself: with no DQ8 measurement of any kind, this architecture gets Spearman
0.299 and AUC 0.643 where the first campaign's matrix transfer got 0.250 and
0.618. That criterion was declared in advance and it passed.

So the architecture does what it was supposed to do. It is a better class II
model than anything else in this repository.

## And it is the worst DQ8 model in this repository

Adding DQ8's own 2,216 training peptides moved almost nothing: 0.299 → 0.306
Spearman, and AUC went down. A network with 56 hidden units and 76,356 training
peptides cannot be nudged by 2,216 more, which is exactly the asymmetry the
earlier campaigns were fighting with a blend weight.

The two new failures say what it learned instead.

**It ranks by hydrophobicity.** r(score, mean Kyte-Doolittle hydropathy) =
**+0.564**, past the ±0.5 limit declared before the run. No previous peptide
model exceeded it: the three matrix campaigns measured +0.485, +0.323 and
+0.344, improving as they got better. The pan-allele network reverses that.

**It misranks the epitope this project exists for.** Insulin B9-23 beats only
341 of 1,000 composition-preserving scrambles of itself — worse than chance.
The matrix models beat 922, 948 and 945. The scrambles have identical
composition, so a score driven by composition cannot tell them apart, and this
one cannot.

## The two tracks have now failed the same way

That is the finding worth carrying out of here.

| | small molecules | peptides |
|---|---|---|
| models tried | 4 scoring functions | 4 model classes |
| what the score tracked instead | molecular size, r = −0.42 to −0.88 | hydrophobicity, r = +0.56 |
| what the known binder did | methyldopa 8th–18th of 51 | B9-23 below the median of its own scrambles |
| what caught it | a pre-registered size/charge limit | a pre-registered hydrophobicity limit |

Both times, a model trained or tuned to optimise an aggregate ranking found a
bulk physical property that correlates with the aggregate label, and both times
it was the specific recognition event it failed to represent. Both times the
confounder limits declared before the run caught it, and in neither case would
the headline metric alone have shown it: AUC 0.640 looks like a near miss.

## Why it probably happened, stated as a reading and not a result

Across 49 class II alleles, hydrophobicity really does predict binding — the P1
pocket of most class II molecules prefers a large hydrophobic anchor. A model
rewarded for average performance over 76,356 peptides from 42 alleles can do
well by learning that, and 7 held-out alleles will agree. DQ8's distinguishing
feature is the opposite: a β57 polymorphism that changes the P9 pocket's charge
preference, which is a specific electrostatic fact about one allele, not a bulk
property. The aggregate objective has no reason to preserve it, and the ensemble
averaging smooths it further.

This is a reading of the numbers, not something this campaign tested. Testing it
would mean checking whether the hydrophobicity correlation is lower on alleles
whose motifs are hydrophobic and higher on DQ8 specifically, which would need a
per-allele breakdown that is not in this manifest.

## What it is not

Not a broken implementation. `tests/test_pannet.py` checks all five analytic
gradients against finite differences, shows the network fits a separable set,
finds a planted register to within one residue far more often than chance, and —
the architectural claim — inverts its answer when each peptide is scored against
the wrong allele, which a model ignoring the groove input could not do.

Not a comparison with NetMHCIIpan. This is a reimplementation of a published
architecture, which is a different act from running their program; no number
here was produced by running it and none may be compared against numbers that
were. See the licensing section of
`campaigns/dq8-peptide-competition/SURVEY.md`.

## Where the peptide track stands after four campaigns

| | Spearman | AUC | hydrophobicity r | B9-23 vs scrambles |
|---|---|---|---|---|
| pan-allele matrix transfer | 0.250 | 0.618 | +0.485 | 922 / 1000 |
| plus DQ8's own folds | 0.423 | 0.669 | +0.323 | 948 / 1000 |
| register and motif count learned | 0.418 | 0.669 | +0.344 | 945 / 1000 |
| pan-allele network | 0.306 | 0.640 | +0.564 | 341 / 1000 |
| **floor: counting residues** | **0.438** | **0.675** | — | — |

Nothing has beaten twenty lines of affinity-weighted counting on DQ8's own
2,216 training peptides. Four model classes, two of them with every measurement
from every class II allele available to them.

The third campaign concluded that the binding constraint is the amount of clean
measured DQ8 affinity rather than the model class. This one was the strongest
available test of that conclusion and it did not overturn it. **The honest next
step is measurement, not computation.**

## What measurement would mean, concretely

The clean DQ8 benchmark is 2,216 training and 554 test peptides. What would
change the answer is a few hundred new DQ8 affinities chosen to sit where the
existing data is thin, measured in one lab, with a similarity-reduced split
built before any model sees them. That is a conversation with a group that runs
peptide-MHC binding assays, and it is the same conversation the small-molecule
track needed and never had.

Until then, the computable objective with measured labels at scale does not
support a volunteer-compute project on this target: the bottleneck is upstream
of anything a pool could run. The one thing in this campaign that a pool would
genuinely have accelerated — the 30 independent networks — took 20 minutes on
one container.

## Do not

- Train a larger network, or a longer ensemble, on the same data. The failure
  is not capacity: a 56-unit network already saturates 2,216 DQ8 peptides, and
  the two new failures are about what the aggregate objective rewards.
- Relax the floor, the confounder limits or the epitope control. The confounder
  limit and the control are the only two things that caught this; the headline
  AUC did not.
- Report AUC 0.640 as "close to the floor" without the hydrophobicity
  correlation and the control beside it.

## Caveat that applies to the whole track

A ranking metric on measured affinity is not a demonstration that a peptide
blocks presentation in a cell. It is the computable proxy, chosen because it has
measured labels at a scale the small-molecule task never had. The assay is still
the arbiter.
