# dq8-screen

Eight pre-registered computational campaigns against HLA-DQ8, published openly, every one
of them negative.

## Status: the target is parked; the platform it produced is not

Work on **this target** stopped after the eighth campaign. The volunteer compute
application built on top of it — [`dq8net`](docs/dq8net.md), server, desktop
client and web dashboard — runs, and is described below under
[The volunteer compute application](#the-volunteer-compute-application).

The target is parked rather than abandoned:
the code runs, the campaigns reproduce, and every result is recorded below and in
`campaigns/*/RESULT.md`. What stopped it was not a failure of the pipeline.

**Four docking scoring functions could not rank small molecules against this groove.** The
scores tracked molecular size (r = −0.42 to −0.88). The one nanomolar compound in the
published screen ranked 40th, 50th, 51st and 50th of 51.

**Four model classes could not beat twenty lines of counting at ranking peptides.** The
most expressive of them — one network over all 49 class II alleles — ranked by
hydrophobicity (r = +0.564) and placed the insulin B9-23 epitope below the median of its
own composition-preserving scrambles.

Both halves failed the same way: a model asked to optimise an aggregate ranking found a
bulk physical property that correlates with the aggregate label, and missed the specific
recognition event. Both times a confounder limit written down before the run is what
caught it, and the headline metric did not.

The binding constraint is measured data, and it sits upstream of computation. The
small-molecule track had three measured actives. The peptide track has 2,216 clean DQ8
training affinities, and the only genuinely parallel computation in the whole project —
thirty independent networks — took twenty minutes on one container. Restarting this target
means a laboratory measuring new affinities first, not more compute.

**Nothing here has been tested in a laboratory.** Docking scores rank candidates; they do
not measure binding. No number in this repository is evidence that any compound or peptide
blocks antigen presentation.

---

## How it started

This was step 1 of the build order in the project architecture: prove the science pipeline
works end to end and produce something real to show a lab, before any server, volunteer
client or game exists. The work-unit split is here, so the same campaign could be handed to
a distributed queue without changing the science.

---

## What it does

```
campaign.yaml  →  register   freeze and hash the definition (the pre-registration)
               →  prepare    fetch 1JK8, strip the peptide, build the receptor and box
               →  run        dock each work unit, one JSON result file per unit per client
               →  check      re-dock controls, compare with locked reference scores
               →  publish    results.parquet, consensus.csv, shortlist.json, manifest.json
```

The target is HLA-DQ8 presenting an insulin peptide, from PDB entry
[1JK8](https://www.rcsb.org/structure/1JK8), "Crystal structure of a human insulin
peptide-HLA-DQ8 complex". The docking box is centred on the P1 anchor pocket, computed as
the centroid of the crystallographic peptide's residues 1–5. That centre is recomputed from
the structure on every run and the campaign fails if it has moved.

## Running it

```bash
pip install -r requirements.txt
./scripts/get_vina.sh ./bin            # AutoDock Vina 1.2.5
export PYTHONPATH=src VINA_BINARY=./bin/vina

python3 -m dq8screen.cli register      # freeze the definition
python3 -m dq8screen.cli prepare       # structure → receptor.pdbqt + box
python3 -m dq8screen.cli lock-controls # reference scores, on a machine you trust
python3 -m dq8screen.cli run           # dock all 4 units (~7 min, 24 compounds)
python3 -m dq8screen.cli replicates    # agreement between clients
python3 -m dq8screen.cli publish       # write the public record
```

`DQ8_CLIENT_ID=some-name` labels which machine produced a result. Run the same unit under
two names to create a replicate.

Tests: `python3 -m pytest tests/ -q` (134 tests, no docking, ~3s).

## The pilot result, honestly

The pipeline works. 24 compounds docked, 0 failures, 30 raw results including one
replicated unit. Replicate spread was 0.00 kcal/mol, so with a fixed seed the method is
exactly reproducible across clients.

**The science result is negative, and that matters more than the pipeline working.**

| Rank | Compound | kcal/mol | Ligand efficiency |
|---|---|---|---|
| 1 | quercetin | −7.46 | 0.339 |
| 2 | naproxen | −7.00 | 0.411 |
| 3 | benserazide | −6.79 | 0.340 |
| 4 | ibuprofen | −6.19 | 0.413 |
| 5 | l-tryptophan | −6.14 | 0.409 |
| 6 | **methyldopa** | **−5.76** | 0.384 |
| … | … | … | … |
| 24 | metformin | −4.69 | 0.521 |

Methyldopa is the one compound in this set with published evidence of blocking DQ8
antigen presentation ([Ostrov et al., JCI 2018](https://www.jci.org/articles/view/97739/pdf)).
It ranks **sixth**, below naproxen, ibuprofen and quercetin, none of which has any reason
to bind DQ8. The top of the list is essentially sorted by molecular size, which is the
oldest failure mode in docking: raw affinity scores reward atom count.

So this configuration does not enrich the known binder. Running it over a billion
compounds would scale that failure, not fix it.

### This has since been followed up, and the pilot had two separate problems

The [validation campaign](campaigns/dq8-pocket-validation/VALIDATION.md) ran the
retrospective check and found both:

1. **The pilot screened the wrong pocket.** The published methyldopa site is P6, 16.9 Å
   from the box used here. Methyldopa was never predicted to bind P1, so this result was
   over-determined.
2. **The scoring does not discriminate in any pocket**, including the right one. The same
   four large aromatic decoys outrank methyldopa everywhere.

A correction to what this file first said: ligand efficiency does **not** rescue the
ranking. Measured properly, methyldopa falls to 15th of 19 by score per heavy atom.
Normalising for size trades a bias toward large compounds for a bias toward tiny ones.

One genuine positive came out of it: in the correct pocket, the best methyldopa pose
reproduces both hydrogen bonds from the published binding model, within 2.9 Å. The
receptor setup and the docking geometry are sound. The scoring function is the problem.

A [second follow-up](campaigns/dq8-scoring-comparison/SCORING.md) tested whether a
different scoring function helps. It does not: Vinardo fails the same criteria and ranks
the active slightly lower. Across the 19 compounds, Vina's score correlates with
heavy-atom count at **r = −0.88**, so roughly three quarters of the ranking is explained
by molecule size alone.

The one consistent positive, under both scoring functions: methyldopa outscores all three
of its measured-inactive close analogues. Ranking analogues around a known binder looks
viable; screening a diverse library does not.

### A third campaign settles it: the scoring function is not the variable

Both failures above used scoring functions with no electrostatic term, while the published
screen's did have one. A [third campaign](campaigns/dq8-electrostatics/ELECTROSTATICS.md)
tested that explanation on a much better test set, after the supplementary tables of Ostrov
et al. were recovered in full and put in [`data/`](data/README.md): all 181 compounds they
screened and tested, with NSC numbers, PubChem CIDs, published scores and ranks.

**AutoDock4's scoring function, which has explicit Coulombic and desolvation terms, fails
too.** Four scoring functions across two engines now fail the same criteria on the same
structure and pocket. The number that settles it: **TATD**, the only nanomolar compound in
the published work, ranks **40th, 50th, 51st and 50th** of the 51–52 compounds, while
quercetin — a decoy with no reported DQ8 activity — takes first place in three arms of four.

Two things from the recovered data reframe the whole approach:

- **The published screen was not size-driven and ours is.** Score versus heavy-atom count
  on their own P6 numbers is **+0.05**, against −0.71 for ours.
- **The published screen did not rank either.** TATD came 29th of their 34 P6 selections;
  methyldopa came 24th of the 39 drugs they tested. 109 of 142 compounds blocked a T-cell
  response. The hits came from measuring a top-N selection, not from the ranking — so
  "rank the known binder at the top" is a criterion the precedent itself would fail, and it
  has been replaced by criteria on chemotype enrichment, congeneric ordering, and limits on
  both the size *and* charge confounders.

The conclusion is not about tuning. A rigid-receptor docking score cannot rank ligands in
this groove: methyldopa's 26 µM affinity sits inside docking's own 2–3 kcal/mol error bar,
an open 25 Å channel buries too little of a 15-atom ligand for the usual terms to dominate,
and the quantity that matters biologically is competition against a peptide anchored in four
pockets at once with HLA-DM-catalysed exchange, which no single-ligand score represents.

Read `campaigns/dq8-pocket-validation/VALIDATION.md`,
`campaigns/dq8-scoring-comparison/SCORING.md` and
`campaigns/dq8-electrostatics/ELECTROSTATICS.md` before using anything here. The short
version: **do not use this to rank small molecules against HLA-DQ8.** The pipeline,
pre-registration machinery and pose geometry are sound and reusable; the scoring is not.

## The peptide track

The computable objective has moved from small-molecule docking to peptide competition for
the same groove, for one reason: the peptide form of this target has **2,741 measured DQ8
binding affinities**, continuous and spanning four orders of magnitude, where the
small-molecule form had three binary labels inside a single log unit — narrower than
docking's own error bar. The data survey and the floor are in
[`campaigns/dq8-peptide-competition/SURVEY.md`](campaigns/dq8-peptide-competition/SURVEY.md).

Two campaigns have run, both pre-registered, and both failed their criteria:

| | pan-allele transfer | plus DQ8's folds | register learned | pan-allele network | floor |
|---|---|---|---|---|---|
| mean Spearman | 0.250 | 0.423 | 0.418 | 0.306 | **0.438** |
| mean AUC | 0.618 | 0.669 | 0.669 | 0.640 | **0.675** |
| r(score, hydrophobicity) | +0.485 | +0.323 | +0.344 | **+0.564** | within ±0.5 |
| insulin B9-23 beats, of 1,000 scrambles | 922 | 948 | 945 | **341** | top quartile |

The floor is affinity-weighted counting of residues at each core position. Twenty lines of
it. So unlike the small-molecule track, **this problem is learnable from the data** — and
the useful number is the one the hyperparameter procedures produced along the way: the same
model reaches **AUC 0.784 on the average held-out class II allele and 0.669 on DQ8**. DQ8
is a harder prediction target than class II in general.

The third campaign tested the two obvious explanations for that gap — that the position of
the binding core was assumed rather than learned, and that one matrix expresses only one
motif — by making both into swept parameters with the previous model as a limiting case.
Selection on held-out training alleles, which never see DQ8, **chose the limiting case**,
and did so monotonically: average AUC falls 0.782 → 0.766 → 0.704 → 0.701 as peptides are
pushed to commit to their single best register. Averaging over registers is a
variance-reduction device, and on 2,216 clean DQ8 training peptides variance is what binds.
A planted-motif test in `tests/test_align.py` confirms the method does recover a real core
from 3,000 peptides, so this is a result about sample size, not a broken implementation.

The fourth campaign built the architecture the published methods actually use: one model
over all alleles with the groove pseudosequence as an input, so the other 102,250 peptides
contribute parameters rather than a prior, trained with the register as a latent variable
and ensembled over five seeds. It is the best class II model here — AUC 0.75 to 0.79 on
held-out training alleles, and with no DQ8 data at all it beats pure matrix transfer on
DQ8 (0.643 against 0.618, a criterion declared in advance). **And it is the worst DQ8 model
here.** It ranks by hydrophobicity (r = +0.564, past the limit declared before the run) and
puts insulin B9-23 below the median of its own composition-preserving scrambles.

**Both tracks have now failed the same way.** Four docking scoring functions ranked by
molecular size; four peptide models ended with the most expressive one ranking by
hydrophobicity. Each time a model asked to optimise an aggregate ranking found a bulk
physical property correlated with the aggregate label and missed the specific recognition
event, and each time a confounder limit fixed before the run is what caught it — the
headline AUC of 0.640 looks like a near miss on its own.

Nothing has beaten twenty lines of affinity-weighted counting. The constraint is the 2,216
clean measured DQ8 training peptides, which is upstream of anything a compute pool could
fix: the one genuinely parallel part of this campaign, 30 independent networks, took 20
minutes on one container. Results:
[`dq8-peptide-competition/RESULT.md`](campaigns/dq8-peptide-competition/RESULT.md),
[`dq8-peptide-blend/RESULT.md`](campaigns/dq8-peptide-blend/RESULT.md),
[`dq8-peptide-alignment/RESULT.md`](campaigns/dq8-peptide-alignment/RESULT.md),
[`dq8-pan-allele-net/RESULT.md`](campaigns/dq8-pan-allele-net/RESULT.md).

**A licensing note that matters for an openly published project.** The IEDB tools download
carries NetMHC's academic software licence, whose clause 7(v) forbids publishing benchmark
results produced by running it. Nothing here builds on the NetMHCIIpan binary or reports
numbers from running it; the training data is published supplementary material and the
IEDB benchmark is a separate download. Any comparison should quote the numbers their own
papers report.

## The covering-protein track

Both earlier tracks asked a ranking question against a handful of measured
labels, and both ended up ranking by a bulk physical property instead — molecular
size, then hydrophobicity. This track asks a geometric question instead, so there
is no aggregate label for a bulk property to stand in for.

The idea is the mirror image of a published result: a de novo mini-binder that
grips a peptide-HLA complex at 9.5 nM in order to *redirect* a T cell to it
([Science, July 2025](https://doi.org/10.1126/science.adv3813)). Type 1 diabetes
wants the opposite — a protein that *covers* the complex so an autoreactive T
cell cannot read it.

Three campaigns, all pre-registered, all reporting a FAIL. The first two are
numpy-only and run anywhere; the third needs a GPU:

**[`dq8-tcr-footprint/FOOTPRINT.md`](campaigns/dq8-tcr-footprint/FOOTPRINT.md)** —
is "the surface a T cell reads" even one patch? Three diabetogenic T cell
receptors crystallised on DQ8 with insulin-derived peptides (6DFX, 6XCO, 6XCP)
were superposed onto 1JK8 and their contacts taken in one frame. They converge:
mean pairwise overlap 0.747, against 0.574 for the 95th percentile of same-sized
random contiguous patches, with two crystal copies of one receptor agreeing
exactly. The consensus footprint is 27 residues and 1,853 Å², and nine of those
residues are the insulin peptide itself rather than the MHC helices — which is
what gives a design any chance of being selective for this complex instead of
suppressing DQ8 presentation wholesale.

Its seventh criterion failed, and usefully: it asked a real receptor to bury 70%
of the footprint's area, and all four bury 47-48%. Not biology — the receptors
bury 902 Å², an ordinary interface. The denominator was wrong, because a residue
joins a 4.5 Å contact set with one atom while the rest of its surface faces away.
The control existed to catch an unreachable target before designs were scored
against it.

**[`dq8-cover-objective/OBJECTIVE.md`](campaigns/dq8-cover-objective/OBJECTIVE.md)** —
the corrected objective, calibrated against that measurement rather than guessed
again, and tested before use. A design is scored on **coverage** (Å² of the
footprint it buries) and **specificity** (the fraction of all area it buries that
lands on the footprint). Coverage alone would reward being large, which is this
project's recurring failure mode; specificity can only fall when a candidate
buries area elsewhere, so the pair cannot be won by size.

Tested against 1,000 poses of the *same* receptors, randomly rotated and slid in
until they just touch the same site — same size, same shape, same composition,
only the orientation removed. Coverage separates perfectly: not one random pose
reaches the weakest real receptor, and the median reaches 5% of it. Specificity
does not separate (0.836 against a declared 0.95) because it is a ratio and a
grazing pose buries 4 Å² that may all happen to be on-footprint. That is a real
defect in the criterion, reported as a failure rather than patched.

Thresholds a design must clear, from the weakest observed receptor: coverage
≥ 867.7 Å², specificity ≥ 0.973, zero clashes under 2.2 Å.

```
dq8screen -c campaigns/dq8-tcr-footprint footprint
dq8screen -c campaigns/dq8-cover-objective objective
dq8screen cover-score --target ... --design ... --footprint ...
```

**[`dq8-binder-pilot/PILOT.md`](campaigns/dq8-binder-pilot/PILOT.md)** — ten
RFdiffusion3 backbones actually designed against that footprint and scored
against those thresholds, on a rented RTX A5000. **Zero of ten pass, which is
what the campaign pre-registered as its expected result**; it also registered
that more than two passing should be read as a suspected scoring bug rather than
a success.

The useful part is how they fail. RFdiffusion3 found the site — a random pose
buries a median 43 Å² of the footprint and these bury 769-1060, with eight of ten
clearing the floor set by a real T cell receptor. All ten fail on specificity
instead: they bury a median 1,006 Å² where a real receptor buries about 902, and
a median 90 Å² of that lands off the footprint against a real receptor's ~24.
They cover the patch and then keep going.

Reported on coverage alone this run reads as eight of ten succeeding on the first
attempt. That is the third time in this project a pre-registered confounder limit
has caught what the headline number would have hidden, and the first time the
thing it caught was not a bulk property standing in for the answer but the
designer over-reaching a target it had correctly located.

Design cost measured: **14.7 s a backbone**, about 25 minutes for 100. The
bottleneck is not compute.

No design here is a candidate for anything. An independent forward fold has not
been run, so these are shapes, not proteins.

```
bash scripts/fetch_assets.sh /workspace # the big downloads, on a cheap box first
bash scripts/runpod_pilot.sh            # paste-and-run on a rented GPU box
python3 scripts/known_answer_check.py   # spiked real receptor, must score 878.7 Å²
```

**Fetch the weights before renting the GPU.** The pipeline needs 5.7 GB of
checkpoints and 3-4 GB of pip wheels, and on a GPU pod all of that downloads
while the GPU sits idle and bills.
[`scripts/fetch_assets.sh`](scripts/fetch_assets.sh) puts them on a volume from
anywhere — a CPU-only pod, a volume terminal, a laptop — and
[`scripts/runpod_pilot.sh`](scripts/runpod_pilot.sh) finds them and skips the
download. It is plain `curl` and does not chmod anything, because a RunPod
network volume at `/workspace` refuses chmod and kills anything that tries
(`git clone` included); the one step that might chmod, `pip`, is staged
elsewhere and copied across.

Sizes and SHA-256s for every checkpoint are pinned in
[`data/checkpoints.json`](data/checkpoints.json), which exists because nothing
upstream verifies them: every `RegisteredCheckpoint` in rc-foundry carries
`sha256=None`, and `foundry install` decides a checkpoint is present by asking
whether the file exists. A GPU run on 14 December died on a 27 MB
`rfd3_latest.ckpt` standing in for 2.7 GB, after `foundry install` had printed
"Installation complete!" over it.
[`scripts/verify_checkpoints.py`](scripts/verify_checkpoints.py) checks a
directory against that pin, against the server's `Content-Length`, and against
the URLs in the installed package — the last of those so that upstream moving a
file is a loud failure rather than a pin that has quietly stopped describing
anything. `proteinmpnn` and `solublempnn` are both exactly 6,681,301 bytes and
are different files, which is the short argument for hashes over sizes.

**[`dq8-binder-fold/REGISTERED.md`](campaigns/dq8-binder-fold/REGISTERED.md)** —
registered 14 December 2026; the result is in
**[`FOLD.md`](campaigns/dq8-binder-fold/FOLD.md)**. Campaign id
`dq8-binder-fold-bc136b1ae82c`. Three changes from the pilot, each argued from
its numbers rather than guessed: binders of **60–85 aa** instead of 85–115,
because 90 residues already spills off the patch; **100 backbones** instead of
ten, because ten could never say anything about yield; and **the forward fold**,
which is the point — RoseTTAFold3 on every designed sequence, asking whether it
comes back as the backbone it was written for. Plus a seed, registered before
the run this time.

It carries one sharp prediction with its comparison numbers already inside the
hash (H1: shorter binders spill less, one-sided Mann-Whitney against the
pilot's ten off-footprint values), four controls that can each refuse an arm
rather than caveat it, and four confounder limits. Expected outcome: zero
designs passing. More than ten passing is registered in advance as a suspected
bug rather than a result.

The one number nobody has is what a forward fold costs: it has never been run
here, and 400 sequences could be twenty minutes or eight hours. So the script
folds five, measures, projects, and stops if the projection exceeds the
registered budget. That measurement is the campaign's floor — even with nothing
passing, the run returns what a fold costs on known hardware, which is what any
later design round has to be budgeted from.

```
bash scripts/fetch_assets.sh /workspace   # the big downloads, off-GPU, first
bash scripts/runpod_fold.sh               # then design, sequence, score, fold
```

**[`dq8-binder-fold/FOLD.md`](campaigns/dq8-binder-fold/FOLD.md)** — it ran on
15 December 2026, on a rented A40, for 1 h 43 m. **Verdict FAIL, 0 of 100
passing, as registered.** Three things came out of it that the headline does not
say.

**The decoy control passed, and that is the real result.** Ten
composition-preserving shuffles of designed sequences, folded the same way,
scored against the backbone each was shuffled from: shuffles land at a median
14.17 Å, the designs at 0.94 Å, and **none of the ten cleared the filter**. The
recurring failure of this project is a score that tracks a bulk property instead
of the thing it claims to measure — size in four docking arms, hydrophobicity in
four peptide arms, interface size in the pilot — and a control like this one
caught every single occurrence. This is the first screen here it has not caught.

**H1 is supported.** Off-footprint area fell from the pilot's median 90.4 Å² to
65.3 Å² over 100 designs, one-sided Mann-Whitney p = 0.026, effect size −0.376.
The comparison values were inside the hash before the run. It is the first
pre-registered hypothesis in this project to survive its own test, and it is a
modest effect read against a ten-point comparison, not a solved problem.

**The geometry moved and still fails.** 56 of 100 clear the coverage floor
against the pilot's 8 of 10, and **3 clear specificity, which no design had ever
done** — the pilot's best was 0.947 against a 0.973 bar, the best here is 0.9814.
One design clears coverage *and* specificity and fails on two clashing atom
pairs. The bar stays at zero; a real receptor's clashes come from being
crystallised on a different peptide, and a design generated against this exact
target has no such excuse.

**The fourth control refused an arm.** RoseTTAFold3 cannot fold DQ8 from
sequence alone — no MSA exists for a de novo binder, so none was given to
anything, and the MHC came back 18.5 Å from its crystal structure. The
registered rule is that over 3.0 Å the complex arm is **uninterpretable**, so
ipTM, the interface PAE and the predicted complex's own geometry were not
applied rather than reported with a caveat. An interface predicted against a
target in the wrong shape says nothing. So the independent forward fold *of the
complex* is still owed, and needs either MSAs for the DQ8 chains or a different
predictor.

Costs, for anyone budgeting a round: 12.4 s a backbone, 3.3 s a sequence,
**8.9 s a monomer fold** on an A40. Every number was recomputed from the raw
structures on another machine and all 510 rows agree to the last digit; the
backbones, sequences and predictions are committed under
`campaigns/dq8-binder-fold/published/`.

### Campaign 5: the complex arm, with alignments

**[`dq8-binder-complex/REGISTERED.md`](campaigns/dq8-binder-complex/REGISTERED.md)**
— registered and run 16 December 2026; the result is
[`COMPLEX.md`](campaigns/dq8-binder-complex/COMPLEX.md). Campaign id
`dq8-binder-complex-b0aec2ef71bd`. It exists to do the thing campaign 4 could
not: check that a designed binder folds *onto* DQ8, not merely into its own
backbone.

**The fix is that the MHC chains are not de novo.** A designed binder has no
homologs, which is why nothing was given an alignment and why the target came
back 18.5 Å from its crystal structure. But DQα, DQβ and insulin are ordinary
natural proteins, and the alignments computed for 1JK8's own chains already
exist. `scripts/fetch_msas.py` fetches nine a3m files against pinned sha256s and
crops them to the campaign's exact target residues — **5,247 rows for DQα,
10,494 for DQβ, 59 for the insulin fragment**. The binder still gets none, in
either arm, and the template hit files that ship beside the alignments are
deliberately not taken: those are coordinates.

Binder length goes to **50–70 residues**, and both sides of that change are
registered: H1 says they spill less, **H2 says they also cover less**.
Registering only the benefit would be the dishonest half of the experiment, and
the reading is registered too — if both hold, length trades spill against
coverage and the useful range is bracketed between 50 and 83 rather than being
"as short as possible".

**The complex arm's gate had to change.** Campaign 4 gated it on designs
clearing every geometry threshold; zero cleared them, as predicted, so the arm
would have folded nothing even with a working target. A measurement behind a
gate expected to be empty is not a measurement. The rule is now three declared
parts: every survivor, the 15 highest specificity (**selected**, and said to
be), and 10 drawn by the seed (**unselected**, and the only ones the
complex-arm hypothesis is tested on).

**And the decoy nothing here has ever run.** Five shuffled binders folded *with*
the target, same path, same alignments. Campaign 4's decoy was the first this
project did not fail — and it covered the monomer arm only. Nothing has ever
asked whether ipTM and the interface PAE tell a designed binder from a shuffle
of it. If they do not, a confident complex means two chains were given to the
model, and the complex arm is the fourth bulk-property screen here rather than
the fix for the third.

One control has already run, on CPU, before any GPU time. A thousand random
placements of the real receptor, from `dq8-cover-objective`'s own procedure and
seed: **0 clear coverage, 164 clear specificity, 0 clear both.** Specificity
alone is cleared by one random pose in six — the conjunction is the screen, and
neither half is. That had been observed since campaign 2 and never
pre-registered; it is registered now.

Scoring was rehearsed at full scale on synthetic input first: **99 seconds of
CPU** for the whole campaign, so scoring stays on the GPU box. And
`tests/test_registered_criteria.py` now fails if any registered criterion,
hypothesis or control has no code applying it — the fault campaign 4 found
twice, once in its rehearsal and once in its real run.

#### What it measured

**[`dq8-binder-complex/COMPLEX.md`](campaigns/dq8-binder-complex/COMPLEX.md)** —
run 16 December 2026 on a rented A40. **Verdict FAIL, 0 of 150 passing, as
registered.** The complex arm produced numbers for the first time in this
project, and the decoy it had never run answered the question above.

**ipTM does not tell a designed binder from a shuffle of it.** All 25 real
complexes and all 5 shuffled decoys clear ipTM ≥ 0.50, with ranges that overlap
completely (0.61–0.87 against 0.62–0.80). The interface PAE separates them: 2 of
25 designs clear ≤ 10 Å, 0 of 5 decoys, and the decoys' best is worse than the
designs' median. The registered limit — more than one of five clearing **both**
means the filter fails as a screen — is met at zero of five, so the control
passes, but only because one half of the conjunction works. That is the fifth
metric here a shuffle has walked straight through, and the first time a
registered partner criterion caught it in the same campaign. Register the
interface PAE as the primary next time and keep ipTM as a column.

**The alignments worked. H3 supported**: the target came back **1.229 Å** from
1JK8 over all 191 residues, against 18.5 Å single-sequence, and the
MSA-delivery control confirms the alignments reached the model rather than two
identical folds agreeing for the wrong reason. **H4 supported**: 0 of the 10
unselected complexes are confident.

**H1 and H2 both not supported, which is the useful negative.** Shortening the
binder from 60–83 to 50–70 changed neither spill (median 65.8 Å² against
campaign 4's 65.3, p = 0.341) nor coverage (79 of 150 against 56 of 100,
p = 0.349). Campaign 4's gain was real and it has saturated. **Length is not the
lever**, and the registered "bracketed between 50 and 83" reading does not
apply, because there is no trade-off to bracket — the response is flat.

**And one registered criterion turned out to be unreachable.** The predicted
complex's geometry was **not applied** to any of the 25. `max_frame_rmsd_A: 1.0`
is registered in the method block as the tolerance for deciding that the target
in a structure really is 1JK8; it was written for the arms where RFdiffusion3
*copies* those coordinates, where the error is 0.04 Å. A *predicted* target can
never be that close — the binder-free control is 1.229 Å and the complexes run
1.33 to 9.23 Å. The threshold has **not** been changed after the fact; the next
campaign must register a tolerance written for predictions, and the 30
predictions already on disk can then be rescored with no GPU time. Note what
this does to the audit: all four of those criteria *had* code applying them, and
`tests/test_registered_criteria.py` cannot see that another registered parameter
makes a criterion impossible to reach. Neither could the full-scale rehearsal,
whose synthetic complexes copied the target and recovered the frame to 0.0004 Å.

The monomer decoy passed again (10 shuffles at a 12.0 Å median against the
designs' 1.05 Å; 0 of 10 cleared), 299 of 450 sequences fold on 119 of 150
backbones, all four confounder limits pass, and 1 of 150 designs cleared
specificity. **A complex fold costs 39.5 s on an A40**, about four and a half
times a monomer fold, which is the number to budget any future complex arm on.

### Campaign 6: tell the generator which residues to leave alone

**[`dq8-binder-exposed/EXPOSED.md`](campaigns/dq8-binder-exposed/EXPOSED.md)** —
registered 16 December 2026, **not run**. Campaign id
`dq8-binder-exposed-11ec8647fdeb`.

Five campaigns and 250 designs have established which criterion the screen dies
on: 135 of 250 clear coverage and 43 have no clashes, but **4 of 250 clear
specificity** and only one of those four also clears coverage. Campaign 5 ruled
out the obvious lever — length changed neither spill nor coverage — so this
campaign asked a question that could be answered from designs already on disk:
*where does the off-footprint area go?*

**It is concentrated.** `scripts/spill_analysis.py` recomputes the per-residue
buried areas that `score_pose` already sums away. Over all 250 designs, five
receptor residues carry 64% of all off-footprint area and ten carry 86%; the
worst three are on the insulin peptide itself (C4, C14, C9) and carry 49%
between them; and every one of the worst eight sits in a *gap* in the consensus
footprint — a residue the three crystallised TCRs do not all touch, wedged
between residues they do. The designs are burying the holes in the footprint.
Mean spill is 72.3 Å² a design and 58.0 Å² of it is on those eight, where the
bar needs under about 24 Å².

**The lever, read out of RFdiffusion3's own input parser**, is `select_exposed`:
a trained conditioning flag that marks a target residue as one that should stay
solvent-exposed. The opposite of a hotspot, and nothing here has ever used it.
So the campaign is an A/B with one variable — 75 backbones with campaign 5's
conditioning exactly, 75 with the same plus `select_exposed` on those eight —
and four hypotheses: does the spill on them fall, does specificity rise, what
does coverage cost, and **is the spill moved rather than removed**. The last is
registered because it is the way the first can be true and worthless.

It also carries three fixes that came out of campaign 5's results, all
registered before the run: a frame tolerance **written for predicted targets**
(3.0 Å, the gate campaign 5 already registered for the same decision, instead of
the 1.0 Å that no prediction could meet); **interface PAE as the interface
criterion with ipTM demoted to a column**, because campaign 5's decoy showed
ipTM clearing for 25 of 25 designs and 5 of 5 shuffles; and binder length left
alone.

**Two new guards, both of which earned their place immediately.**
`tests/test_threshold_reachability.py` makes every numeric threshold name the
positive control that ought to satisfy it, recomputes the verdict rather than
believing the campaign's own answer, and demands a written justification for any
threshold its control fails — which is exactly what campaign 5's 1.0 Å tolerance
would have failed, and is asserted as a regression test. And the full-scale
rehearsal now places one predicted target in three *off* the reference; it used
to place every one exactly on it, which is why it could not see campaign 5's
worst fault. On its first run with that fixture it found two registered rules
with no code behind them.

**One result is already in, from CPU.** Applying the new 3.0 Å tolerance to
campaign 5's predictions on disk — without touching that campaign's registered
output — gives this project its first predicted coverage numbers, and they are
bad: of 18 complexes whose geometry can now be applied, **13 bury nothing at all
on the footprint** while burying a median 462.6 Å² elsewhere. Read it carefully
rather than as a verdict: one backbone's three sequences land consistently at
589–633 Å², and two of the five shuffled decoys land with *more* coverage than
the real designs' median. That is why the complex arm is registered as secondary
here, with no hypothesis tested on it.

Projected cost on an A40, from rates now measured rather than guessed: about
**2 h 30 m**, against a registered 240-minute budget.

## The volunteer compute application

December 2026. The project's original goal was a program that uses a personal
machine's compute — or a community pool — against a computable method for type 1
diabetes. That program now exists and runs: **`dq8net`**, a work-unit server, a
desktop client with a control panel, and a public web dashboard, on top of the
campaign machinery above. Full documentation: [`docs/dq8net.md`](docs/dq8net.md).

```bash
pip install -e .                                 # numpy and pyyaml, nothing else
dq8net-admin seed                                # prepare and queue the campaigns
dq8net-server --port 8080                        # dashboard on http://127.0.0.1:8080
dq8net-worker --server http://127.0.0.1:8080     # donate, with a control panel
```

**What volunteers compute.** The covering-protein objective: for a candidate
structure on the DQ8-insulin surface, how much of the consensus T cell receptor
footprint it buries and what fraction of everything it buries lands there. Pure
geometry, numpy only, about a second a candidate, and deterministic — which is
what makes a stranger's answer checkable at all.

**A departure from the step-3 architecture, deliberately.** That document chose
BOINC for the docking track and a custom queue later. The docking track is
parked. The workload that exists is the binder design track, and it splits into
a CUDA generation step that stays with whoever rents the GPU and a scoring step
that any laptop can do. So the custom queue was built first, around scoring.

**How a stranger's answer is trusted.** Sampled redundancy — a tenth of units
are answered twice and compared, a disagreement buys a third opinion, and a unit
nobody agrees on is reported unresolved rather than averaged. Spiked
known-answer units that a client cannot distinguish from real work: the control
is the real T1D3 receptor, and a volunteer reproduces its published
878.7 Å² / 0.9737. A client that gets the control wrong is quarantined and
everything it ever answered goes back in the queue. In the other direction the
client verifies the payload hash and every input's content hash before it runs
anything, so the server cannot quietly change what was published.

The pre-registered pass criteria travel inside the payload hash, and the
dashboard shows each campaign's registered expectation next to its progress bar.
Three times in this project a confounder limit caught what a headline number
missed; a page that only showed progress would be the fourth place to be fooled.

**Measured on this container:** about one candidate a second a core, 100
candidates scored in 1m35s on two threads, units of 20 poses taking 17-20s.

## Design notes

**The campaign definition is the pre-registration.** `campaign.yaml` is hashed to produce
the campaign id, and the hash covers the shortlist cutoff and the docking binary's sha256.
Editing it after registration is refused: results produced afterwards would not belong to
the published campaign. A changed method is a new campaign, never a revision, because a
published screen whose definition shifted afterwards is worthless to a reader.

**Verification has two layers, and neither is trusted alone.** Control ligands with locked
reference scores catch a broken or modified client. Replicated units catch
irreproducibility. Both ran clean here. Per the architecture, the shortlist is still
re-docked centrally before any compound is ordered: the volunteer network is a filter, not
the last word.

**Results are append-only.** One file per (unit, client), so a replicate never overwrites
the first machine's answer, and the consensus step reports the mean and the spread rather
than silently picking one.

**Everything is published, negatives included.** `results.parquet` holds every result from
every client. The compounds that scored badly are half the value to the next person.

## Layout

```
campaigns/dq8-p1-pilot/
  campaign.yaml                  the pre-registration
  library.smi                    24 compounds: catechol/amino-acid series plus decoys
  published/                     the public record (this is also the live record)
    campaign.registered.json     frozen definition + hash
    controls.lock.json           reference scores for methyldopa and caffeine
    results.parquet / .csv       every result from every client
    consensus.csv                one row per ligand, mean and spread
    shortlist.json               candidates past the pre-declared −6.0 cutoff
    manifest.json                counts, checks, licences, caveat
  _work/                         scratch: structure, receptor, poses (not published)

src/dq8screen/
  campaign.py   definition, hashing, append-only guard, work units
  receptor.py   fetch, strip, recompute the box, prepare the PDBQT
  ligands.py    SMILES → 3D → PDBQT, deterministic
  dock.py       run one work unit
  verify.py     controls and replicate agreement
  publish.py    the public record
  structure.py  PDB parsing, sequence alignment, Kabsch, Shrake-Rupley SASA
  footprint.py  the covering track: TCR footprint, objective, random-pose null
  design.py     prepare a remote design run, score what comes back
  fold.py       the forward fold: self-consistency, controls, the survivors gate
  cli.py        the commands above

scripts/
  fetch_assets.sh         the big downloads, before a GPU is rented
  runpod_pilot.sh         paste-and-run design + score on a rented GPU box
  runpod_fold.sh          the same, plus sequences and the forward fold
  fold_controls.py        the target-interpretability control for the fold arm
  verify_checkpoints.py   size, hash and URL checks for the checkpoints
  known_answer_check.py   a real receptor through the scorer, must give 878.7 Å²

data/
  checkpoints.json        pinned size + SHA-256 for every checkpoint used

src/dq8net/      the volunteer compute application (see docs/dq8net.md)
  protocol.py    what a work unit is, how it is hashed, how answers are compared
  runners.py     the only module that touches science; calls dq8screen
  admin.py       dq8net-admin: seed campaigns, queue designs, report
  server/        store.py, campaigns.py, api.py, http.py + the web dashboard
  worker/        client.py, engine.py, app.py + the desktop control panel
```

`structure.py` and `footprint.py` are numpy-only by design and import nothing
else from this package. A volunteer client that only scores covering designs
needs neither rdkit nor meeko nor a licence, and gets bit-identical numbers.

## Licences

The repository is licensed **Apache-2.0** (see `LICENSE`). Data CC BY 4.0, candidates and
designs CC0. Published as produced, with no embargo, per the project's openness decision.

One inconsistency, left deliberately: both campaign definitions record `license_code: MIT`,
because that was the intent when they were registered. Those files are hashed into their
campaign ids, so editing them would invalidate the published records. `LICENSE` is
authoritative; the next campaign definition should say Apache-2.0.
