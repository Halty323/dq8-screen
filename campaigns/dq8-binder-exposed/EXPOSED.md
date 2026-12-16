# dq8-binder-exposed — registered 16 December 2026, NOT RUN

Campaign id `dq8-binder-exposed-11ec8647fdeb`. The definition is
[`campaign.yaml`](campaign.yaml); the id is the first twelve hex digits of the
SHA-256 of its canonical JSON, so any change to the file makes a different
campaign rather than a quiet revision of this one.

**Nothing here has run on a GPU.** This document records what is registered and
why, before the run, which is the point of registering it. Two things in it
*have* already run, both on CPU and both reported below as such: the spill
analysis that chose the campaign's one variable, and a rescore of campaign 5's
predicted complexes under the frame tolerance this campaign registers.

---

## Why this campaign exists

Five campaigns, 250 scored designs, none passing. The criterion they die on is
not in doubt:

| criterion | cleared, over campaigns 4 and 5 |
|---|---|
| coverage ≥ 867.7 Å² | 135 of 250 |
| zero hard clashes | 43 of 250 |
| **specificity ≥ 0.973** | **4 of 250** |
| all three | 0 of 250 |

Only one of those four specificity-clearers also clears coverage, and it fails
on two clashing atom pairs. Among the 18 designs that clear coverage *and* have
no clashes, the best specificity is 0.9601 — a gap of 0.013, which is about
13 Å² of misplaced surface.

Campaign 5 ruled out the obvious lever. Taking binder length from 60–85 down to
50–70 moved neither spill (65.8 vs 65.3 Å², p = 0.341) nor coverage (0.527 vs
0.560, p = 0.349). **Length is not the lever and this campaign does not touch
it.**

Specificity falls only when a binder buries area off the footprint. So the
question that chooses the next lever is *where that area goes* — and that is
answerable from designs already on disk.

## What the spill analysis found (CPU, before the campaign was written)

`scripts/spill_analysis.py` recomputes the per-residue buried areas that
`score_pose` already sums into coverage and specificity, and reports them
instead of summing them. Over all 250 designs:

- **The spill is concentrated, not diffuse.** The worst five receptor residues
  carry 64.0% of all off-footprint area; the worst ten carry 85.6%; the worst
  twenty carry 98.2%.
- **The worst three are on the insulin peptide itself** — C4, C14 and C9 in
  1JK8's numbering — and carry 49.4% between them.
- **Every one of the worst eight sits in a gap in the footprint**: a residue the
  three crystallised TCRs do not all touch, wedged between residues they do.

| residue (1JK8) | mean Å² a design | share of all spill | designs touching |
|---|---|---|---|
| C/4/ALA | 12.88 | 17.8% | 231 / 250 |
| C/14/GLY | 12.83 | 17.7% | 144 / 250 |
| C/9/CYS | 10.04 | 13.9% | 220 / 250 |
| B/74/GLU | 6.34 | 8.8% | 198 / 250 |
| B/65/LYS | 4.20 | 5.8% | 114 / 250 |
| B/63/SER | 4.10 | 5.7% | 78 / 250 |
| A/67/LYS | 3.84 | 5.3% | 57 / 250 |
| C/3/GLU | 3.74 | 5.2% | 207 / 250 |
| *(ninth: A/60/LEU)* | *2.24* | *3.1%* | *67 / 250* |

The registered rule is "at least 5% of all off-footprint area", which selects
exactly these eight; the ninth is at 3.1%, so the cut is not near a tie. The
list, the rule and the source file's SHA-256 are all inside the campaign hash,
and `design.prepare` re-derives the list from the source and refuses to run if
it does not reproduce.

Mean spill is **72.3 Å² a design, 58.0 Å² of it on those eight**. Clearing
coverage at 867.7 Å² and specificity at 0.973 together needs off-footprint area
under about 24 Å². So the eight residues are not a detail: they are the whole of
the gap between this generator and the bar.

**The designs are burying the holes in the footprint.**

## The lever

`rfd3/inference/input_parsing.py` accepts `select_exposed` alongside
`select_hotspots`, and maps it to the annotation `("rasa_bin", 2, 3)`: the
selected residues are set to the *exposed* bin against a default of
*unspecified*. It is the opposite of a hotspot — a trained conditioning signal
saying a target residue should still be solvent-exposed in the designed complex.
Nothing in this project has ever used it.

Its training frequency is written into the campaign rather than assumed:
`design_base.yaml` sets `calculate_rasa: 0.6` and `keep_protein_motif_rasa: 0.1`,
the latter commented *"Small to prevent noisy input to model"*. So RASA
conditioning was present in a majority of training examples but was usually
dropped on the fixed motif, which is exactly where this campaign puts it. **The
signal is real and it is a minority one.** That is said in advance so that an
empty result is not reinterpreted afterwards as "the flag does nothing".

## The experiment

Two arms, 75 backbones each, one variable.

| | baseline | exposed |
|---|---|---|
| contig | identical | identical |
| hotspots | all 27 footprint residues | all 27 footprint residues |
| binder length | 50–70 | 50–70 |
| `select_exposed` | **absent** | **C4,C14,C9,B72,B63,B61,A67,C3** |
| seed | 20261220 | 20261221 |
| backbones | 75 | 75 |

The renumbered labels are what reach rfd3, and 1JK8's numbering does not survive
the trip: chain B shifts by two, and chain A does not shift at all, because 1JK8
numbers both A9 and A9A and the insertion code cancels the offset. Both the
1JK8 labels and the renumbered line are registered, and `prepare` checks one
against the other rather than trusting either.

Two separate rfd3 invocations, not one inputs file with two top-level keys:
rfd3's dataset is keyed on those names and nothing in the package states how
`n_batches` divides across several of them. Two runs of 15 × 5 is unambiguously
75 each.

### Why the baseline arm is run again rather than taken from campaign 5

Campaign 5's 150 designs are the obvious baseline and would have cost no GPU at
all. They are not the primary comparison, for the reason campaign 5 wrote into
its own H1 caveat: a comparison between two single runs of a stochastic
generator on two different pods measures the difference between two samples, not
between two settings. Campaign 5's H1 and H2 were both read that way and both
came back flat. Paying 75 backbones — about 16 minutes of A40 — to put the
control inside the same run, on the same card, in the same hour, is the fix for
the weakest part of the last two campaigns.

Campaign 5's 150 are still used, as the **A/B interpretability control**: see
below.

## The four hypotheses

| | prediction | test |
|---|---|---|
| **H1** | the exposed arm buries less area on the eight registered residues | one-sided Mann-Whitney, *less* |
| **H2** | the exposed arm's specificity is higher | one-sided Mann-Whitney, *greater* |
| **H3** | the exposed arm clears the coverage floor **less** often | one-sided Fisher exact, *less* |
| **H4** | the exposed arm buries **more** area on residues that are neither footprint nor registered | one-sided Mann-Whitney, *greater* |

H1 is the direct test of the mechanism and the only one with a mechanism behind
it. H2 is the one that matters and is a longer shot. H3 is the cost beside the
benefit — registering only the benefit would be the dishonest half, the same
reason campaign 5 registered its H2 beside its H1 for length.

**H4 is the way H1 can be true and worthless.** Told to keep eight residues
exposed, the model can satisfy that by burying eight others; the campaign would
then report a supported H1, an unmoved specificity and a mechanism that does
nothing. If H1 and H4 are both supported, the honest headline is that the
conditioning *redirects* spill rather than reducing it, whatever H2 says. That
reading is registered now so it cannot be rewritten later.

The readings for the other combinations are registered too, in
`hypotheses.H3_exposed_conditioning_costs_coverage.why_this_is_registered`.

## The control that can declare the whole campaign uninterpretable

New, and the thing campaigns 4 and 5 did not have. The baseline arm's
off-footprint distribution is compared with campaign 5's 150 designs — same
conditioning, same length range, same model, different pod — and the
rank-biserial effect size of *that* comparison is reported beside the effect
size of exposed-against-baseline.

**If run-to-run is as large as the treatment, the A/B is reported as
UNINTERPRETABLE and no hypothesis is read as supported, whatever its p-value.**
The nominal result is still printed, under `supported_nominally`, so nothing is
hidden; it simply does not count. This is the first time anything in this
project has measured how much of a between-campaign difference is just the
generator.

## What else this campaign fixes, from campaign 5's results

### The frame tolerance for predicted complexes: 3.0 Å, not 1.0

Campaign 5 registered `method.max_frame_rmsd_A: 1.0` and applied it to its
predicted complexes. All 25 therefore had their geometry **not applied** — not
because the designs were bad, but because the threshold was written for the arms
where rfd3 *copies* the target coordinates (measured frame recovery 0.0395 Å
over 250 designs) and no prediction can be that close. Its own binder-free
target control, which is as good as this pipeline gets, is 1.229 Å.

3.0 Å is **not a new number chosen after seeing that**. It is the
interpretability gate campaign 5 already registered, for exactly the same
decision — is a predicted DQ8 still DQ8 — and this campaign applies it to the
predicted complexes as well as to the binder-free control. Campaign 5's 25
complexes split cleanly on it: 18 at or under 2.80 Å, then a gap, then 7 from
6.07 to 9.23 Å.

`method` now carries both tolerances, with the designed one unchanged at 1.0 Å.

### Interface PAE is the criterion; ipTM is a column

Campaign 5 ran the first complex decoy this project has ever had — five
composition-preserving shuffles folded *with* the target, same path, same
alignments — and it settled this:

| | designs (n=25) | shuffles (n=5) |
|---|---|---|
| ipTM ≥ 0.50 | **25 of 25** | **5 of 5** |
| ipTM range | 0.608–0.865 | 0.622–0.798 |
| interface PAE ≤ 10 Å | 2 of 25 | 0 of 5 |
| best interface PAE | 9.31 Å | 21.03 Å *(worse than the designs' median, 19.84)* |

ipTM is the fifth confidence metric in this project that a composition-
preserving shuffle has walked straight through. So `confident_interface` now
means interface PAE alone, ipTM is measured, reported and compared with the
decoy but decides nothing, and the decoy's registered limit is written on the
half that works. A criterion changed because of a registered control's result,
before the next run, is the only kind of change to a criterion that is allowed.

## The reachability guard — campaign 5's fault class, turned into machinery

Campaign 5's 1.0 Å tolerance had code behind it, passed
`tests/test_registered_criteria.py`, and passed a full-scale rehearsal whose
synthetic complexes copied the target and recovered the frame to 0.0004 Å. **A
criterion can be implemented, tested, rehearsed and still be impossible**, and
what made it impossible was another registered parameter in the same file.
Nothing in this repository could see that.

So every numeric threshold now declares the **positive control** that ought to
satisfy it, and whether that control does. `tests/test_threshold_reachability.py`
recomputes every `satisfied` from the control's value rather than believing the
campaign's own answer, and requires a written justification on any threshold its
control fails.

Ten thresholds are declared. Nine are satisfied by their controls. One is not:

> **`max_hard_clashes: 0`** — the T1D3 crystallographic pose has 4 clashing atom
> pairs. Deliberate, and unchanged for five campaigns: the real receptors clash
> because they were crystallised on a *different* insulin peptide and superposed
> here, which is crystallographic slack rather than a property of a receptor. A
> design generated against this exact target in this exact frame has no such
> excuse.

That is the case the justification field exists for, rather than as an escape
hatch for the other kind. Checked against campaign 5: its `max_frame_rmsd_A` at
1.0 Å, with the binder-free control at 1.229 Å, comes out `satisfied: false`
with no justification — which is the failure this block exists to produce, and
is asserted as a regression test.

## What the full-scale rehearsal found

`scripts/rehearse_scoring.py campaigns/dq8-binder-exposed --backbones 150
--per-backbone 3` puts the whole campaign through every arm on synthetic input
in **about 100 seconds of CPU**. It found two registered rules with no code
behind them, both before any GPU time:

1. **`fold.complex_slate.per_arm` was registered and unread**, so the slate came
   back 8 + 8 drawn from the pooled eligible set. The complex arm's folds would
   have described whichever arm happened to fold better, in a campaign whose
   entire point is the comparison. Now drawn per arm, 8 + 8 each, with a seed
   per arm derived from the registered one. The existing criteria guard did not
   catch this — the key was spelled correctly, it simply was not read — so that
   guard now checks every slate key against the code that reads it.

2. **The CSV header was taken from the first row.** Rows are not all the same
   shape: a complex whose target landed outside the tolerance carries
   `geometry_not_applied` and one inside does not. Whether the results could be
   written at all depended on which prediction sorted first, and the failure
   lands at the packaging step, after every GPU minute has been paid for.

The rehearsal could only find these because its fixture was changed first. **It
used to place every predicted target exactly on the reference**, which is
precisely why it could not see campaign 5's worst fault. One complex in three is
now displaced well past any plausible tolerance, so both branches of the frame
check are exercised on every rehearsal: the last run scored 32 complexes, 22
with the frame recovered and 10 with geometry not applied.

## Already run on CPU: campaign 5's complexes under the new tolerance

`scripts/rescore_complex_frames.py` applies the 3.0 Å tolerance to campaign 5's
30 predictions, which are still on disk. It does not touch campaign 5's
campaign.yaml or overwrite its published results — a result obtained under a
threshold a campaign did not register is not that campaign's result — and it
writes its own report under its own id:
[`published/rescored_complex_frames.json`](published/rescored_complex_frames.json).

**18 of the 25 predicted complexes now have geometry applied, and this is the
first time this project has ever had a predicted coverage number. It is bad.**

| | min | median | max |
|---|---|---|---|
| predicted coverage (Å²), n=18 | 0.0 | **0.0** | 633.4 |
| predicted specificity, n=18 | 0.0 | **0.0** | 0.8978 |
| predicted off-footprint (Å²), n=18 | 72.1 | 462.6 | 1121.4 |

**Only 5 of 18 bury anything at all on the footprint.** Thirteen bury nothing on
it while burying a median 462.6 Å² elsewhere on the receptor: when RoseTTAFold3
folds the complex, it mostly puts the binder somewhere other than the site it
was designed against. 0 of 18 clear the predicted geometry.

Two things make this worth reading carefully rather than quoting as a verdict:

- **The signal is not pure noise.** One backbone, `11_model_1`, accounts for
  three of the five that land, at coverage 589–633 Å² and specificity
  0.79–0.90 across its three sequences. Consistency across sequences of one
  backbone is not what noise looks like.
- **The decoys land too.** Of the five shuffled binders, two have geometry
  applied, and they score coverage 500–893 Å² — *more* than the real designs'
  median. On this evidence RF3's placement of a de novo binder may carry little
  information about the designed interface at all, which would make predicted
  coverage a sixth metric a shuffle walks through. There are two decoys here, so
  this is a reason to keep the decoy running and not yet a result.

This is why the complex arm is registered as **secondary** in this campaign, with
no hypothesis tested on it. It runs to keep its decoy control alive and because
it is the only thing that exercises the tolerance this campaign fixes. Reported,
not concluded from.

## Cost

Projected from rates campaigns 4 and 5 measured on an A40 — 12.4 s a backbone,
3.3 s a sequence, 8.9 s a monomer fold, 39.5 s a complex fold. Every number in
the projection has now been measured on the hardware, which was not true of
campaign 5's.

| step | count | projected |
|---|---|---|
| design | 150 backbones (2 × 75) | 31 min |
| sequences | 450 | 25 min |
| monomer folds | 450 | 67 min |
| complex folds | 39 (32 slate + 5 decoy + 2 target) | 26 min |
| **total** | | **≈ 2 h 30 m** |

Registered budget 240 minutes. If the projection does not fit, the complex arm
is cut in a registered order: best slates first, then random slates, neither
below four per arm, and the five scrambled complexes are never cut. If four and
four per arm do not fit, the complex arm is reported as NOT RUN rather than run
partially.

## What is expected

**Zero designs clearing every criterion.** That has been the expected and the
actual result of all five campaigns. More than fifteen passing is registered in
advance as a suspected bug until the frame RMSDs, the chain mapping and the
known-answer control have been read by hand.

Of the four hypotheses, H1 is the one most likely to be supported. H2 is the one
that matters and is a longer shot. H4 is registered because it is the way H1 can
be true and worthless.

## How to run it

```
bash scripts/fetch_assets.sh /workspace   # on any cheap box: checkpoints,
                                          # wheels and the alignments
tmux new -s run                           # on the GPU; the terminal will drop
bash scripts/runpod_exposed.sh
```

Bring back `exposed-results.tar.gz`. `runpod_exposed.sh` shares its prologue
byte-identically with the other three pod scripts (`tests/test_assets.py` fails
on drift), runs the target control before any design, and checks the two arm
inputs differ in exactly one key before spending a GPU minute.

---

Nothing produced by this campaign is a candidate for anything. A design that
clears every criterion in `campaign.yaml`, complex arm included, is a
computational hypothesis about a protein that has never been made, and a
predicted interface is a prediction and not a measurement.
