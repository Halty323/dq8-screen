# Track B's objective function, and what 1,000 random poses say about it

Campaign `dq8-cover-objective-3eca1dfe9e85`, run 13 December
2026. Pre-registration: `campaign.yaml`. Results:
`published/objective.json`, `published/shortlist_thresholds.json`.

**Verdict: FAIL** — three of four criteria passed. The one that failed localises
a genuine defect in the metric, and the defect has a straightforward fix that is
*not* applied here, because it was not pre-registered. Details below.

## What a design has to be scored on

The previous campaign established a target: a 27-residue, 1,853 Å² patch on
HLA-DQ8 + insulin B:9-23 that three characterised diabetogenic T cell receptors
share, nine residues of it the peptide itself. This campaign fixes the number a
designed protein is judged by, and tests that number before any GPU time is
spent producing designs to feed it.

Two quantities, both pure geometry in 1JK8's frame:

- **coverage** — Å² of the consensus footprint's free solvent-accessible
  surface the candidate buries.
- **specificity** — of all the area the candidate buries anywhere on the
  complex, the fraction that lands on the footprint.

Coverage alone is the trap this project has now walked into twice. Four docking
scoring functions ended up ranking DQ8 ligands by molecular size; four peptide
models ended up ranking by hydrophobicity. Both times a score that rewarded an
aggregate quantity found a bulk physical property correlated with it. A score
that rewards burying area rewards being large: a protein big enough to drape
over the whole molecule maximises coverage and tells you nothing about
recognition.

Specificity closes that door by arithmetic rather than by a correlation limit
bolted on afterwards. Burying area off the footprint can only lower it. The
bigger and less discriminating a candidate is, the worse it does.

## The null: the same protein, dropped at a random angle

A pose null, not a size null. Each observed receptor is rotated uniformly at
random about its own centre and slid in along the complex-to-footprint normal
until its closest heavy-atom approach is exactly 3.2 Å — a van der Waals
contact. The null protein therefore has the same size, the same shape and the
same amino acid composition as the real one, and arrives at the same site. The
only thing removed is the orientation.

That isolates the one thing the objective is supposed to measure. If random
orientations score as well as the crystallographic orientation, the objective is
measuring bulk and contact area, not complementarity, and it must not be used to
rank designs.

The slide is solved in closed form rather than searched: along a fixed
direction the separation of one atom pair is a quadratic in the offset, so first
contact is the largest root over all pairs — one pass, exact to 10⁻⁶ Å
(`test_contact_offset_lands_exactly_on_the_touch_distance`).

## Results

Four observed receptors:

| interface | receptor | coverage Å² | total buried Å² | specificity |
|---|---|---|---|---|
| 6DFX-copy1 | T1D3 | 878.7 | 902.5 | 0.974 |
| 6DFX-copy2 | T1D3 | 874.2 | 898.3 | 0.973 |
| 6XCO | A1.9 | 893.2 | 909.6 | 0.982 |
| 6XCP | A2.13 | 867.7 | 890.2 | 0.975 |

Four independent receptors agree on coverage to within 3% and on specificity to
within 1%. A real receptor buries 97-98% of its interface area on the consensus
footprint and almost nothing elsewhere.

1,000 random poses (250 per interface):

| | p5 | median | p95 | p99 |
|---|---|---|---|---|
| coverage Å² | 3.8 | 43.4 | 143.1 | 226.1 |
| specificity | 0.089 | 0.680 | 1.000 | 1.000 |

| criterion | value | limit | |
|---|---|---|---|
| S1 random poses below every real receptor on coverage | **1.000** | ≥ 0.95 | pass |
| S2 random poses below every real receptor on specificity | **0.836** | ≥ 0.95 | **FAIL** |
| S3 every real receptor's own specificity | **0.973** | ≥ 0.90 | pass |
| S4 median random coverage, as fraction of real | **0.049** | ≤ 0.60 | pass |

**Coverage separates completely.** Not one of 1,000 random poses of the receptor
itself reaches the coverage of the weakest real receptor; the median random pose
achieves 5% of it, and the 99th percentile achieves 26%. Orientation is doing
essentially all the work. This is the result the campaign was run for.

**Correlation with size: r = -0.008 for coverage, +0.012 for specificity.** For
the first time in this project, the objective does not track a bulk property.
That is a weaker statement than it looks — the null varies orientation, not size,
so this measures that the metric is not *dominated* by atom count at fixed
composition, not that a larger protein could not score better. The size trap is
instead handled structurally, and is a test rather than a hope
(`test_a_large_indiscriminate_candidate_loses_on_specificity`).

## Why S2 failed, and the fix that is deliberately not applied

Specificity is a ratio, and 16% of random poses have a near-zero denominator. A
pose that barely grazes the surface buries 4 Å², and if those 4 Å² happen to lie
on the footprint its specificity is 1.000 — better than any real receptor. The
null's specificity p95 is exactly 1.0 for that reason.

So **specificity is meaningless as a standalone screen**. It is informative only
above a floor of buried area. That is a real defect in the criterion as
registered, and it is reported as a failure rather than patched.

The obvious fix is to apply specificity only to candidates that clear a coverage
floor. As an **unregistered observation**: zero of the 1,000 random poses clear
both thresholds together, because none clears coverage at all. That number is
not a passed criterion and is not treated as one. A third campaign would have to
pre-register the conjunction — coverage floor first, specificity second — before
it could be claimed. Writing it down here and calling it a pass would be exactly
the goalpost-moving this project's discipline exists to prevent.

## A caveat worth stating plainly

The observed receptors show 4-33 atom pairs closer than 2.2 Å after being moved
into 1JK8's frame. They are not clashes in their own crystals; they appear
because each receptor was crystallised on DQ8 carrying a *different* insulin
peptide (a mimotope or a hybrid peptide) and is being scored here against the
native B:9-23 side chains of 1JK8. The random poses, seated at exactly 3.2 Å,
have none by construction, so the clash filter discarded nothing and introduced
no bias in either direction. But it means the crystallographic poses are not
exactly placeable in this frame, and the coverage figures for the real receptors
carry roughly that much slack.

## Thresholds a design must clear

From `published/shortlist_thresholds.json`, set at the weakest observed
receptor, so a design has to do at least what a real one does:

- coverage ≥ **867.7 Å²**
- specificity ≥ **0.973**
- hard clashes (< 2.2 Å) = **0**

Scoring one design:

```
dq8screen cover-score \
  --target    campaigns/dq8-tcr-footprint/_work/structures/1JK8.pdb \
  --design    my_design_placed_on_the_target.pdb \
  --footprint campaigns/dq8-tcr-footprint/published/consensus_footprint.json
```

numpy only, about a second, no GPU and no licence. That property is the point:
a volunteer client can recompute the score and get the same number, which is
what makes this half of the project distributable at all.

## What is still owed

This objective judges a *placed* protein. It does not produce one, and it does
not predict whether a designed sequence folds into the shape it was designed
for. Track B still needs a generative step (RFdiffusion3) and an independent
forward fold (AlphaFold2 or equivalent) to rank designs before synthesis, which
is where the published precedent spends its compute — a mini-binder against
peptide-HLA at 9.5 nM, from 100 backbones and 2,600 sequences, of which 4
backbones passed an interface-pAE filter and 2 of 5 tested designs bound
(Science, July 2025, `10.1126/science.adv3813`).

Neither of those can run in this container: it has no GPU, and the official
weights for RFdiffusion3, ProteinMPNN and SolubleMPNN are all served from
`files.ipd.uw.edu`, which this environment's network policy blocks. What this
campaign provides is the thing that would otherwise be missing when a GPU does
arrive: a target and a calibrated objective, both measured rather than assumed,
with the metric's known defect written down.
