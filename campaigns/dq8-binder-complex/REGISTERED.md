# dq8-binder-complex: registered 16 Dec 2026, not yet run

**Campaign id `dq8-binder-complex-b0aec2ef71bd`.** The definition is frozen in
`published/campaign.registered.json` and every scorer re-verifies that hash
before it will produce a number. `campaign.yaml` is the pre-registration; read
it rather than this file where the two could differ.

This is campaign 5. It does two things, in this order of importance:

1. **It makes the complex arm runnable.** Campaign 4's complex arm was refused
   by its own control and the independent fold *of the complex* is still owed.
2. **It takes binder length to 50–70 residues**, and measures both sides of
   that change rather than only the side that looks good.

## What campaign 4 left, in numbers

| | campaign 4, `dq8-binder-fold-bc136b1ae82c` |
|---|---|
| verdict | FAIL, 0 of 100, as registered |
| coverage ≥ 867.7 Å² | 56 of 100 |
| specificity ≥ 0.973 | **3 of 100** — no design in this project had ever cleared it |
| zero clashes | 19 of 100 |
| all three | 0 |
| closest | `13_model_1`: 924.6 Å² / 0.9739, failing on **2** clashing atom pairs |
| monomer decoy | **passed** — 0 of 10 shuffles cleared; 14.17 Å vs the designs' 0.94 Å |
| H1 (shorter spills less) | **supported**, p = 0.026 |
| complex arm | **refused by its own control** |

The target control is the one that matters here. RoseTTAFold3 folded DQα + DQβ
+ the insulin peptide, single-sequence, to **18.525 Å** CA RMSD from 1JK8 over
191 residues, at pLDDT 0.6374. The registered rule said that above 3.0 Å a
predicted interface means nothing, so ipTM, the interface PAE and the predicted
complex's own geometry were **not applied** rather than quoted with a caveat.

So what campaign 4 established is that its sequences fold into the shapes they
were written for. What it could not establish is that they fold onto DQ8.

## The fix: the MHC chains are not de novo

A designed binder has no homologs, which is why nothing was given an alignment.
But DQα, DQβ and insulin are ordinary natural proteins with thousands of
relatives, and the alignments computed for **1JK8's own chains** already exist
in OpenProteinSet.

`scripts/fetch_msas.py` downloads nine a3m files against the sha256 pinned in
`data/msa_sources.json`, merges the three sources per chain, and crops them to
this campaign's exact target residues:

| chain | rows | columns | sources merged |
|---|---|---|---|
| A (DQα) | **5,247** | 84 | uniref90 9,281 + bfd_uniclust 1,949 + mgnify 70 |
| B (DQβ) | **10,494** | 93 | uniref90 10,000 + bfd_uniclust 1,884 + mgnify 129 |
| C (insulin B1–14) | 59 | 14 | 1 + 59 + 1 |

Fifty-nine relatives for a fourteen-residue peptide is not an error; it is what
a peptide's alignment looks like.

**Those depths are registered inside the hash** (`fold.msa.registered_depths`)
and `write_campaign_msas` refuses a crop that does not match them. The reason
is specific: atomworks indexes MSA columns by residue position within the
entity, so an alignment one column too wide or too narrow hands every residue
its neighbour's profile — a confident prediction and no exception. Registering
the depth also pins *which* alignment the campaign ran with, so a deeper UniRef
next year cannot quietly change the inputs of a published campaign.

The **binder gets no alignment, in either arm**, and there is none to give it.

**The template hit files that ship beside the alignments (`pdb70_hits.hhr`) are
deliberately not taken.** Those are coordinates. An a3m is sequence text, so
the leak control's static guarantee still holds, and `template_selection` stays
null — at inference RF3 *would* honour a template if one were passed.

## The complex arm's gate had to change

Campaign 4 gated the complex arm on designs clearing every geometry threshold
**and** the monomer filter. Zero cleared the geometry thresholds, exactly as it
had predicted in advance, so the arm would have folded nothing even with a
working target. **A measurement behind a gate expected to be empty is not a
measurement.**

The registered rule here is three parts, and the difference is declared rather
than quietly introduced:

| slate | how it is chosen | what it can be read as |
|---|---|---|
| survivors | all three geometry thresholds **and** the monomer filter | still expected to be empty; folded first if not |
| best, 15 | highest specificity among designs whose sequence folds | **selected on specificity, which this arm re-measures.** Describes the best designs, not the population |
| random, 10 | drawn by the registered seed, no reference to any score | the unbiased arm, and the only one H4 is tested on |

They are reported separately and never pooled; a design appears in exactly one.

## The control nothing in this project has ever run

Every arm of this project that was ever broken was broken by a decoy. Docking
ranked by molecular size. The peptide models ranked by hydrophobicity. The
pilot's interface score tracked interface size. Campaign 4 was the first screen
a decoy did not break — and **that decoy tested the monomer arm only.**

Nothing has ever asked whether ipTM and the interface PAE tell a designed
binder from a shuffle of it. If they do not, a confident complex means "two
chains were given to the model", and the complex arm is the fourth
bulk-property screen in this project rather than the fix for the third.

So: **five composition-preserving shuffles folded *with* the target**, through
the same path and the same alignments. More than one of five clearing both
ipTM ≥ 0.50 and worst interface PAE ≤ 10 means the complex arm fails as a
screen, whatever the designs scored. It runs even when the target control
refuses the arm, because knowing the filter does not discriminate is worth
having either way.

## The hypotheses, with their comparison numbers inside the hash

**H1 — shorter binders spill less.** 50–70 aa against campaign 4's 60–83.
One-sided Mann-Whitney, α 0.05. The comparison is campaign 4's hundred
published off-footprint values, **pinned by the sha256 of
`campaigns/dq8-binder-fold/published/designs.json`**
(`ba3a08ca…fb5a7c87`, median 65.3 Å²). For a hundred values a content hash is
strictly stronger provenance than transcription: a hundred numbers copied by
hand can be mistyped, a hash cannot, and `score_designs` refuses to run the
test if the file has moved.

**H2 — and they also cover less.** The fraction clearing the 867.7 Å² coverage
floor is predicted to fall below campaign 4's 56 of 100. One-sided Fisher exact
on the 2×2, α 0.05, exact integer arithmetic via `math.comb` — verified against
`scipy.stats.fisher_exact(alternative="less")` to the digit.

H2 is the cost of the change H1 predicts the benefit of, **and registering only
the benefit would be the dishonest half of the experiment.** The reading is
registered too: if both are supported, length trades spill against coverage and
the useful range is bracketed between 50 and 83 — not "as short as possible".
If H1 holds and H2 does not, 50–70 dominates and the next campaign goes shorter.

**H3 — the alignments make the target interpretable.** CA RMSD below 3.0 Å,
from 18.525 Å single-sequence. n = 1, so it is a threshold and not a statistic.
**This is the one criterion the campaign expects to pass**, and saying so in
advance is the point: if it fails, the complex arm is refused a second time and
the campaign reports that MSAs were not enough — a result about the predictor,
not about any design, and not a reason to loosen the gate.

**H4 — most complexes are not confident.** Fewer than half of the random slate
clears both ipTM and the interface PAE. The precedent took 100 backbones to 4
on its interface filter. If more than half clear it, **read the complex decoy
first**: that is either unusually good designs or a filter that does not
discriminate, and only the decoy tells them apart.

## One control has already run, and it closes an old gap

`dq8-cover-objective` measured coverage and specificity separately against a
thousand random placements of the real receptor. Coverage separated perfectly;
specificity did not separate at all, because it is a ratio — a grazing pose
buries four square ångströms and all four may be on the footprint. That the
conjunction is never cleared was then **observed and never pre-registered**,
while every campaign since used the conjunction as its pass criterion.

Registered here, and run on CPU before any GPU time
(`scripts/null_conjunction.py`, `published/null_conjunction.json`), using
`dq8-cover-objective`'s own procedure and its own seed so these are the same
thousand poses and not a new sample that resembles them:

| | of 1,000 random poses |
|---|---|
| coverage ≥ 867.7 Å² | **0** (median 43.3 Å², p95 143.1, max 355.6) |
| specificity ≥ 0.973 | **164** (median 0.680, p95 **1.000**) |
| **both** | **0** |

Registered limit: more than 5 of 1,000 would mean the conjunction is reachable
by chance and the pass criteria are not a screen. **PASS.** And the middle row
is the point: specificity on its own is cleared by one random pose in six. The
conjunction is the screen; neither half is.

## Every registered criterion has code behind it, and that is now checked

The same fault was found twice in campaign 4. Its dress rehearsal found three
registered pass criteria — ipTM, interface PAE, and "the predicted complex must
itself clear geometry" — with **no code behind them**: the row carried ipTM and
interface PAE as columns and nothing ever compared them with their thresholds.
Then the real run found a fourth, one of the four registered confounder limits.
That one passed once implemented, so no verdict changed; it could as easily
have gone the other way.

`tests/test_registered_criteria.py` is the durable fix. It reads
`campaign.yaml` and fails if any registered criterion, hypothesis or control is
not mapped to code that applies it, and fails in the other direction too, so a
stale mapping cannot hide a criterion that was removed. It was checked against
all four kinds of gap: an unimplemented criterion, a stale map entry, an
untested hypothesis, and a control nothing runs.

## Rehearsed before any GPU time

`scripts/rehearse_scoring.py campaigns/dq8-binder-complex --backbones 150
--per-backbone 3` puts the whole scoring path through synthetic input at this
campaign's real scale, in the formats rfd3 and rf3 emit. It copies the campaign
first, because the scorers publish.

| step | seconds |
|---|---|
| score_designs, 150 backbones | 50.6 |
| fold_inputs, 450 sequences | 14.7 |
| score_folds monomer, 450 | 16.7 |
| score_folds scramble, 10 | 0.3 |
| score_folds scramble_complex, 5 | 4.9 |
| complex_slate + fold_inputs for the slate of 25 | 0.9 |
| score_folds complex, 25 | 11.0 |
| complex_arm_report, target controls, MSA delivery | 0.2 |
| **total** | **99.2** |

Scoring does not need to move off the GPU box. The slate filled both halves
from 63 eligible designs, both decoys scored, and the target controls and the
MSA-delivery control produced verdicts.

## What it costs, and the number nobody has

Projected from campaign 4's measured A40 rates — 12.4 s a backbone, 3.3 s a
sequence, 8.9 s a monomer fold:

| step | projection |
|---|---|
| 150 backbones | 31 min |
| 450 sequences | 25 min |
| 450 monomer folds | 67 min |
| 2 target controls + 5 decoy complexes + ~25 complexes | **unknown** |

**A complex fold has never been measured by anyone here.** The two target
controls run first and are themselves the probe: same composition, minus the
binder. Registered budget is 240 minutes, and if the projection does not fit,
the complex arm is cut in a registered order — best slate first, then random,
neither below five, **the five decoys never** — and if five and five and five
do not fit, the arm is reported as NOT RUN rather than run partially.

## How to run it

```
# on any cheap box, or a volume terminal
bash scripts/fetch_assets.sh /workspace     # 5.7 GB of checkpoints, the
                                            # wheels, and 3.5 MB of alignments

# on the GPU
bash scripts/runpod_complex.sh
```

Bring back `complex-results.tar.gz`. Read `published/target_control.txt` before
quoting anything from the complex arm: it carries both the 3.0 Å gate and the
MSA-delivery control, and either can make the arm uninterpretable.

## What a pass would and would not mean

Nothing produced here is a candidate for anything. A design clearing every
criterion in this file, complex arm included, is a computational hypothesis
about a protein that has never been made, and **a predicted interface is a
prediction and not a measurement.** Zero passing is the expected result; more
than fifteen is registered in advance as a suspected bug.
